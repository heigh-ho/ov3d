"""Measure the proposal, size-prior and joint NMS parameters on the 64-frame validation splits.

python scripts/run_core_sensitivity.py --out build/core_sensitivity_full --workers 8

Each scene shares its raw YOLOE detections across settings. Results are pooled over
the full split with the same matcher and vertex counts as the main evaluation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing as mp
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np

from ov3d_refine.config import config_hash, device_cache_root, get, load_config
from ov3d_refine.data.gt import load_gt
from ov3d_refine.data.labels import get_semantic_eval_ids, get_vocabulary
from ov3d_refine.evaluate.instance import category_protocol, instance_metrics, match_scene
from ov3d_refine.evaluate.semantic import confusion, iou_counts, miou_from_counts, multilabel_top1_confusion
from ov3d_refine.predictions import RegionMasks
from ov3d_refine.runtime.cache import ArtifactCache
from ov3d_refine.runtime.workers import configure_worker, worker_environment

DATASETS = ("replica", "scannet200", "scannetpp_v2")
PARAMETERS = {
    "match": ("instances.consensus.match_iou", (0.4, 0.5, 0.6)),
    "size": ("semantics.size_strength", (0.075, 0.15, 0.30)),
    "sigma": ("semantics.nms_sigma", (0.075, 0.15, 0.30)),
    "containment": ("semantics.nms_contain_alpha", (0.4, 0.68, 0.9)),
}


def settings():
    grid = {"full": []}
    for name, (key, (low, _, high)) in PARAMETERS.items():
        for value in (low, high):
            grid[f"{name}_{value}"] = [f"{key}={value}"]
    for sigma in (0.075, 0.30):
        for containment in (0.4, 0.9):
            name = f"sigma_{sigma}_containment_{containment}"
            grid[name] = [*grid[f"sigma_{sigma}"], *grid[f"containment_{containment}"]]
    # Relative pooling exponent and absolute evidence exponent in the region score.
    pooling_modes = {0: "false", 1: "linear", 2: "true"}
    for alpha, mode in pooling_modes.items():
        for beta in (0, 1, 2):
            if (alpha, beta) != (2, 2):  # the full model supplies this cell
                grid[f"iou_{alpha}_{beta}"] = [f"semantics.iou_weight={mode}", f"semantics.iou_mass_power={beta}"]
    return grid


class SceneDetections(ArtifactCache):
    """Hold one scene's raw detections in RAM, using the pipeline's input/model keys."""
    def __init__(self, root):
        super().__init__(root)
        self.frames = {}

    def get_yoloe(self, key):
        if key.digest not in self.frames:
            prediction = super().get_yoloe(key)
            if prediction is not None:
                self.frames[key.digest] = prediction
        return self.frames.get(key.digest)

    def put_yoloe(self, key, prediction):
        self.frames[key.digest] = prediction


@lru_cache(None)
def configs(path, dataset):
    from ov3d_refine.top1_calibration import transductive

    variants = {name: load_config(path, overrides, dataset=dataset) for name, overrides in settings().items()}
    # This sweep pools class-wise AP over the split. A common factor per class leaves that AP
    # unchanged, whereas fitting a separate factor for each scene would change its ranking.
    for cfg in variants.values():
        if transductive(cfg):
            cfg["semantics"]["top1_calibration_table"] = None
    return variants


@lru_cache(None)
def models(path, dataset):
    from ov3d_refine.pipeline import load_models
    return load_models(configs(path, dataset)["full"], lazy=True)


def initialize_worker(threads):
    from ov3d_refine.pipeline import set_cpu_threads
    set_cpu_threads(threads)
    configure_worker(1, torch_threads=1)


def measure(path, out, dataset, scene, fingerprint):
    from ov3d_refine.pipeline import run_scene

    dest = out / dataset / "scenes" / f"{scene}.pkl.gz"
    variants = configs(path, dataset)
    base = variants["full"]
    vocabulary = base["data"]["vocabulary"]
    gt = load_gt(scene, base["paths"]["prepared_root"], vocabulary)
    keep = gt.eval_mask if gt.eval_mask is not None else slice(None)
    sem_gt = gt.semantic[keep] if gt.semantic_multilabel is None else gt.semantic_multilabel[keep]
    inst_gt = gt.instance_ids(vocabulary)
    class_ids, _ = get_vocabulary(vocabulary)
    protocol = category_protocol(vocabulary)
    scene_models = models(path, dataset)
    cache = SceneDetections(device_cache_root(base, str(scene_models.device)))
    states = {}
    for name, cfg in variants.items():
        run = run_scene(scene, cfg, scene_models, cache=cache)
        if name != "full" and run.ledger.model_calls.get("yoloe_images", 0):
            raise ValueError(f"{scene}/{name}: detector inputs changed after the reference run")
        if run.num_vertices != gt.num_vertices or len(cache.frames) != 64:
            raise ValueError(f"{scene}: unexpected mesh or frame count")
        r = run.result
        masks = RegionMasks(r["regions"].indptr, r["regions"].leaves, r["point_to_leaf"], run.num_leaves)
        labels = np.asarray(r["labels"], np.int64)
        scores = np.asarray(r["scores"], np.float32)  # same precision as instances.npz
        valid = labels >= 0
        matches = match_scene(inst_gt, masks, labels[valid], scores[valid], protocol,
                              mask_indices=np.flatnonzero(valid), eval_mask=gt.eval_mask)
        pred = np.asarray(r["sem_labels"])[keep]
        conf = (confusion(sem_gt, pred, class_ids) if sem_gt.ndim == 1
                else multilabel_top1_confusion(sem_gt, pred, class_ids))
        states[name] = (matches, iou_counts(conf))
        del r, run, masks
    record = dict(fingerprint=fingerprint, scene=scene, detector_keys=sorted(cache.frames), states=states)
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wb", compresslevel=1) as stream:
        pickle.dump(record, stream, protocol=5)
    tmp.replace(dest)


def collect(out, dataset, scenes, configs_by_name, fingerprint):
    vocabulary = configs_by_name["full"]["data"]["vocabulary"]
    ids, _ = get_vocabulary(vocabulary)
    matches = {name: {} for name in configs_by_name}
    counts = {name: np.zeros((3, len(ids)), np.float64) for name in configs_by_name}
    for scene in scenes:
        with gzip.open(out / dataset / "scenes" / f"{scene}.pkl.gz", "rb") as stream:
            record = pickle.load(stream)
        if record["fingerprint"] != fingerprint or record["scene"] != scene:
            raise ValueError(f"{scene}: inconsistent experiment record")
        for name, (state, terms) in record["states"].items():
            matches[name][scene] = state
            counts[name] += terms
    rows = []
    for name, evidence in matches.items():
        metrics = instance_metrics(evidence, category_protocol(vocabulary))
        sem = miou_from_counts(*counts[name], ids, eval_class_ids=get_semantic_eval_ids(vocabulary))
        rows.append(dict(dataset=dataset, variant=name, scenes=len(scenes), ap=metrics["ap"],
                         ap50=metrics["ap50"], miou=float(sem["miou"])))
    dest = out / dataset / "metrics.csv"
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{dataset}: {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--out", type=Path, default=Path("build/core_sensitivity_full"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    for dataset in args.datasets:
        variants = configs(args.config, dataset)
        base = variants["full"]
        for key, (_, default, _) in PARAMETERS.values():
            value = get(base, key)
            if value != default:
                raise ValueError(f"{key}: expected the published default {default}, found {value}")
        sem = base["semantics"]
        if sem["iou_weight"] is not True or sem["iou_mass_power"] not in (None, 2):
            raise ValueError("The full-model reference must use squared IoU in both scoring roles")
        split = Path(base["paths"]["prepared_root"]) / "split.txt"
        scenes = split.read_text().split()
        if set(scenes) != set(Path(base["data"]["split_file"]).read_text().split()):
            raise ValueError(f"{split}: prepared scenes differ from the configured validation split")
        if not scenes or len(scenes) != len(set(scenes)):
            raise ValueError(f"{split}: expected a nonempty list of unique scenes")
        manifest = dict(dataset=dataset, scenes=scenes, configs={k: config_hash(v) for k, v in variants.items()},
                        base_config=base, overrides=settings(),
                        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        manifest_text = json.dumps(manifest, indent=2, sort_keys=True)
        fingerprint = hashlib.sha256(manifest_text.encode()).hexdigest()
        target = args.out / dataset
        states = target / "scenes"
        states.mkdir(parents=True, exist_ok=True)
        manifest_file = target / "manifest.json"
        if manifest_file.is_file() and manifest_file.read_text() != manifest_text:
            raise ValueError(f"{manifest_file}: settings changed, choose a new --out directory")
        manifest_file.write_text(manifest_text)
        missing = [scene for scene in scenes if not (states / f"{scene}.pkl.gz").is_file()]
        if missing:
            with worker_environment(1), ProcessPoolExecutor(
                    args.workers, mp_context=mp.get_context("spawn"),
                    initializer=initialize_worker, initargs=(args.threads,)) as pool:
                jobs = {pool.submit(measure, args.config, args.out, dataset, scene, fingerprint): scene
                        for scene in missing}
                for i, job in enumerate(as_completed(jobs), len(scenes) - len(missing) + 1):
                    job.result()
                    print(f"{dataset} {i}/{len(scenes)} {jobs[job]}", flush=True)
        collect(args.out, dataset, scenes, variants, fingerprint)


if __name__ == "__main__":
    main()
