"""Scene-pooled bootstrap and paired randomisation for saved predictions.

No inference is performed. Instance matching is computed once from the saved masks;
resamples reuse SceneMatchState and are evaluated in bounded batches. All public
metric computations use fractions; the JSON report expresses scores in percent
and differences/uncertainty in percentage points.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence
import csv
import json
import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..data.gt import load_gt
from ..data.labels import get_semantic_eval_ids, get_vocabulary
from ..predictions import read_output_task, read_partition, read_region_masks, require_final_top1_scores
from .instance import InstanceProtocol, SceneMatchState, ap_matrix, category_protocol, match_scene, summarize
from .semantic import confusion, iou_counts, miou_from_counts, multilabel_top1_confusion

METRICS = ("miou", "ap", "ap50")
DEFAULT_SEED = 20261106


@dataclass
class DatasetEvidence:
    scenes: tuple[str, ...]
    class_ids: np.ndarray
    confusion: np.ndarray | None = None
    instances: tuple[SceneMatchState, ...] | None = None
    protocol: InstanceProtocol | None = None
    semantic_eval_ids: np.ndarray | None = None


def _validate_evidence(data: DatasetEvidence, metrics: Sequence[str]) -> None:
    n, c = len(data.scenes), len(data.class_ids)
    if not n or len(set(data.scenes)) != n:
        raise ValueError("evidence needs distinct, nonempty scene IDs")
    if not metrics or len(set(metrics)) != len(metrics) or any(m not in METRICS for m in metrics):
        raise ValueError(f"metrics must be a nonempty, distinct selection from {METRICS}")
    if "miou" in metrics:
        a = data.confusion
        if a is None or a.shape != (n, c, c + 1) or a.dtype.kind not in "iu" or np.any(a < 0):
            raise ValueError(f"semantic evidence must be nonnegative integer confusion ({n}, {c}, {c + 1})")
    if any(m in metrics for m in ("ap", "ap50")):
        if data.instances is None or len(data.instances) != n or data.protocol is None:
            raise ValueError("instance metrics need one match state per scene and an instance protocol")


def pooled_metrics(data: DatasetEvidence, weights: np.ndarray, metrics: Sequence[str] = METRICS) -> dict[str, np.ndarray]:
    """Recompute each dataset metric after pooling weighted scenes, never mean scene metrics.

    ``weights[b, s]`` is the multiplicity of scene s in resample b. The AP routine
    consumes these multiplicities directly, including repeated GT and predictions.
    """
    _validate_evidence(data, metrics)
    weights = np.asarray(weights, np.float64)
    if weights.ndim != 2 or weights.shape[1] != len(data.scenes):
        raise ValueError("weights must have shape (resamples, scenes)")
    if not np.isfinite(weights).all() or np.any(weights < 0) or np.any(weights.sum(axis=1) <= 0):
        raise ValueError("each resample needs finite nonnegative weights with positive total")
    out = {}
    if "miou" in metrics:
        counts = np.stack([np.stack(iou_counts(a)) for a in data.confusion])
        tp, gt, pred = [weights @ counts[:, k] for k in range(3)]
        out["miou"] = np.asarray(miou_from_counts(tp, gt, pred, data.class_ids,
                                                 eval_class_ids=data.semantic_eval_ids)["miou"])
    if any(m in metrics for m in ("ap", "ap50")):
        ap, ar = ap_matrix(data.instances, data.protocol, weights=weights)
        values = summarize(ap, ar, data.protocol)
        out.update({m: values[m] for m in metrics if m in ("ap", "ap50")})
    return out


def scene_groups(scenes: Sequence[str], group_by: str = "scene") -> tuple[str, ...]:
    """ScanNet repeat scans sceneXXXX_YY share room sceneXXXX; other IDs stay distinct."""
    if group_by not in ("scene", "room"):
        raise ValueError("group_by must be scene or room")
    if group_by == "scene":
        return tuple(scenes)
    return tuple(re.sub(r"^(scene\d+)_\d+$", r"\1", s) for s in scenes)


def paired_object_interval(differences_by_scene: dict[str, list[float]]) -> list[float] | None:
    """95% percentile interval (points) on the mean object-level difference, resampling rooms."""
    totals = {}
    for differences, room in zip(differences_by_scene.values(), scene_groups(tuple(differences_by_scene), "room")):
        total, count = totals.get(room, (0.0, 0))
        totals[room] = total + sum(differences), count + len(differences)
    if not totals:
        return None
    sums, counts = np.array(list(totals.values())).T
    draws = np.random.default_rng(0).integers(len(counts), size=(10000, len(counts)))
    n = counts[draws].sum(axis=1)
    valid = n > 0
    if not valid.any():
        return None
    means = sums[draws].sum(axis=1)[valid] / n[valid]
    return np.percentile(100 * means, [2.5, 97.5]).tolist()


def _distribution(values: np.ndarray, point: float) -> dict:
    finite = values[np.isfinite(values)]
    if not len(finite):
        raise ValueError("all bootstrap resamples have undefined metric (no evaluated GT/classes)")
    return {
        "point": float(point * 100),
        "bootstrap_mean": float(finite.mean() * 100),
        "bootstrap_se": float(finite.std(ddof=1) * 100) if len(finite) > 1 else None,
        "bootstrap_ci95": (np.percentile(finite, [2.5, 97.5]) * 100).tolist(),
        "valid_bootstrap_samples": len(finite),
    }


def compute_statistics(reference: DatasetEvidence, variant: DatasetEvidence | None = None, *,
                       metrics: Sequence[str] = METRICS, resamples: int = 2000, seed: int = DEFAULT_SEED,
                       batch_size: int = 16, groups: Sequence[str] | None = None,
                       progress: Callable[[str, int, int], None] | None = None) -> dict:
    """Bootstrap pooled scores and paired deltas; test by swapping whole sampling units.

    At most eight units use all 2**units swaps. Larger comparisons use
    ``resamples`` random swaps with the (extreme+1)/(draws+1) correction. The
    two-sided statistic is abs(variant-reference). Significance requires both
    p<0.05 and a percentile 95% interval excluding zero, without multiplicity
    correction. Cluster bootstrap samples rooms uniformly and keeps all their
    scans together; the default samples scenes independently.
    """
    metrics = tuple(metrics)
    _validate_evidence(reference, metrics)
    if resamples < 2 or batch_size < 1:
        raise ValueError("resamples must be >= 2 and batch_size >= 1")
    if variant is not None:
        _validate_evidence(variant, metrics)
        if (reference.scenes != variant.scenes or not np.array_equal(reference.class_ids, variant.class_ids)
                or not np.array_equal(reference.semantic_eval_ids, variant.semantic_eval_ids)):
            raise ValueError("paired evidence must have the same ordered scenes and semantic classes")
        if reference.protocol is not None and variant.protocol is not None:
            a, b = reference.protocol, variant.protocol
            if a.name != b.name or not np.array_equal(a.class_ids, b.class_ids):
                raise ValueError("paired instance protocols differ")
    groups = tuple(reference.scenes if groups is None else groups)
    if len(groups) != len(reference.scenes) or any(not isinstance(g, str) or not g for g in groups):
        raise ValueError("groups must provide one nonempty string per scene")
    units = list(dict.fromkeys(groups))
    unit_of_scene = np.array([units.index(g) for g in groups], np.int64)
    n, g = len(reference.scenes), len(units)
    datasets = [reference] + ([variant] if variant is not None else [])
    points = [pooled_metrics(d, np.ones((1, n)), metrics) for d in datasets]
    if any(not np.isfinite(v).all() for p in points for v in p.values()):
        raise ValueError("the observed dataset metric is undefined (no evaluated GT/classes)")
    boots = [{m: np.empty(resamples) for m in metrics} for _ in datasets]
    boot_seed, swap_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(boot_seed)
    for start in range(0, resamples, batch_size):
        stop = min(start + batch_size, resamples)
        counts = rng.multinomial(g, np.full(g, 1.0 / g), size=stop - start)
        weights = counts[:, unit_of_scene]
        for d, data in enumerate(datasets):
            values = pooled_metrics(data, weights, metrics)
            for m in metrics:
                boots[d][m][start:stop] = values[m]
        if progress:
            progress("bootstrap", stop, resamples)
    report = {
        "schema_version": 1,
        "score_units": "percent; deltas, intervals and standard errors in percentage points",
        "delta_definition": "variant_minus_reference",
        "num_scenes": n, "num_units": g, "scenes": list(reference.scenes),
        "groups": [{"id": u, "scenes": [s for s, k in zip(reference.scenes, groups) if k == u]} for u in units],
        "settings": {"resamples": resamples, "seed": seed, "batch_size": batch_size,
                     "confidence_level": 0.95, "alpha": 0.05, "multiple_comparison_correction": None,
                     "bootstrap": "percentile; sampling units resampled with replacement",
                     "undefined_bootstrap_metrics": "omit undefined draws and report valid_bootstrap_samples"},
        "metrics": {m: {"reference": _distribution(boots[0][m], points[0][m][0])} for m in metrics},
    }
    if variant is None:
        report["settings"]["randomization"] = None
        return report
    combined = DatasetEvidence(
        scenes=tuple(f"reference:{s}" for s in reference.scenes) + tuple(f"variant:{s}" for s in variant.scenes),
        class_ids=reference.class_ids,
        confusion=np.concatenate((reference.confusion, variant.confusion)) if "miou" in metrics else None,
        instances=reference.instances + variant.instances if reference.instances is not None else None,
        protocol=reference.protocol,
        semantic_eval_ids=reference.semantic_eval_ids,
    )
    exact = g <= 8
    draws = (1 << g) if exact else resamples
    extremes = {m: 0 for m in metrics}
    deltas = {m: float(points[1][m][0] - points[0][m][0]) for m in metrics}
    rng = np.random.default_rng(swap_seed)
    for start in range(0, draws, batch_size):
        stop = min(start + batch_size, draws)
        if exact:
            swaps = ((np.arange(start, stop, dtype=np.uint64)[:, None] >> np.arange(g, dtype=np.uint64)) & 1)
        else:
            swaps = rng.integers(0, 2, size=(stop - start, g))
        swaps = swaps[:, unit_of_scene].astype(np.float64)
        weights = np.concatenate((1 - swaps, swaps), axis=1)
        reverse = np.concatenate((swaps, 1 - swaps), axis=1)
        values = pooled_metrics(combined, np.concatenate((weights, reverse)), metrics)
        b = stop - start
        for m in metrics:
            null_delta = values[m][b:] - values[m][:b]
            extremes[m] += int(np.count_nonzero(np.abs(null_delta) >= abs(deltas[m]) - 1e-12))
        if progress:
            progress("randomization", stop, draws)
    report["settings"]["randomization"] = {
        "mode": "exact" if exact else "monte_carlo", "draws": draws,
        "two_sided_statistic": "abs(variant_minus_reference)",
        "p_value": "extreme/draws" if exact else "(extreme+1)/(draws+1)",
    }
    for m in metrics:
        report["metrics"][m]["variant"] = _distribution(boots[1][m], points[1][m][0])
        delta_boot = boots[1][m] - boots[0][m]
        paired = _distribution(delta_boot, deltas[m])
        paired["delta"] = paired.pop("point")
        p = extremes[m] / draws if exact else (extremes[m] + 1) / (draws + 1)
        paired["randomization_p_two_sided"] = float(p)
        lo, hi = paired["bootstrap_ci95"]
        paired["significant"] = bool(p < 0.05 and (lo > 0 or hi < 0))
        report["metrics"][m]["paired"] = paired
    return report


def discover_scenes(run_dir: str | Path) -> tuple[str, ...]:
    run_dir = Path(run_dir)
    manifest = run_dir / "split_manifest.csv"
    if manifest.is_file():
        with manifest.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        scenes = [r["scan_id"] for r in rows]
    else:
        scenes = []
        if (run_dir / "scenes").is_dir():
            scenes = [p.name for p in (run_dir / "scenes").iterdir() if p.is_dir() and
                      ((p / "semantic_predictions.npz").is_file() or
                       (p / "instance_predictions/instances.npz").is_file())]
        if not scenes and (run_dir / "aggregate/per_scene_confusion.npz").is_file():
            with np.load(run_dir / "aggregate/per_scene_confusion.npz", allow_pickle=False) as a:
                scenes = [str(s) for s in a["scenes"]]
    if not scenes or len(set(scenes)) != len(scenes):
        raise ValueError(f"{run_dir}: scene list is empty or contains duplicates")
    return tuple(sorted(scenes))


def _scene_evidence(job: tuple) -> tuple:
    run_dir, scene, prepared_root, vocabulary, scannetpp_classes, need_semantic, need_instances = job
    scene_dir = Path(run_dir) / "scenes" / scene
    gt = load_gt(scene, prepared_root, vocabulary, scannetpp_instance_classes=scannetpp_classes)
    if vocabulary in ("replica51", "scannetpp100"):
        from .run_eval import _validate_replica_geometry
        _validate_replica_geometry(scene_dir, scene, prepared_root, gt.num_vertices, vocabulary)
    keep = gt.eval_mask
    ids, _ = get_vocabulary(vocabulary)
    conf = state = None
    if need_semantic:
        path = scene_dir / "semantic_predictions.npz"
        with np.load(path, allow_pickle=False) as a:
            if read_output_task(a, path) not in ("all", "semantic"):
                raise ValueError(f"{path}: semantic statistics require output_task=all or semantic")
            pred = a["labels"]
        if pred.shape != (gt.num_vertices,):
            raise ValueError(f"{scene}: semantic predictions and GT have different vertex counts")
        selected = slice(None) if keep is None else keep
        if gt.semantic_multilabel is not None:
            conf = multilabel_top1_confusion(gt.semantic_multilabel[selected], pred[selected], ids)
        else:
            conf = confusion(gt.semantic[selected], pred[selected], ids)
    if need_instances:
        protocol = category_protocol(vocabulary, scannetpp_classes)
        path = scene_dir / "instance_predictions/instances.npz"
        point_to_leaf, num_leaves = read_partition(scene_dir / "partition.npz")
        if len(point_to_leaf) != gt.num_vertices:
            raise ValueError(f"{scene}: predictions and GT have different vertex counts")
        with np.load(path, allow_pickle=False) as a:
            if read_output_task(a, path) not in ("all", "instance-top1"):
                raise ValueError(f"{path}: Top-1 statistics require output_task=all or instance-top1")
            masks, labels, scores = read_region_masks(a, path, point_to_leaf, num_leaves), a["labels"], a["scores"]
        if labels.shape != (len(masks),) or scores.shape != labels.shape or labels.dtype.kind not in "iu":
            raise ValueError(f"{path}: invalid Top-1 labels/scores")
        active = np.flatnonzero(labels >= 0)
        state = match_scene(gt.instance_ids(vocabulary), masks, labels[active], scores[active], protocol,
                            mask_indices=active, eval_mask=keep)
    return scene, conf, state


def _source_metadata(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path.resolve()), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_evidence(run_dir: str | Path, vocabulary: str, metrics: Sequence[str] = METRICS, *,
                  prepared_root: str | Path | None = None, workers: int = 1,
                  progress: Callable[[str, int, int], None] | None = None) -> tuple[DatasetEvidence, dict]:
    """Load saved confusion or compute missing statistics once; never write into a run.

    For mIoU-only evaluation, existing per_scene_confusion.npz needs no GT files.
    Instance states remain in memory and are not cached on disk.
    """
    run_dir = Path(run_dir).resolve()
    if workers < 1:
        raise ValueError("workers must be >= 1")
    scenes = discover_scenes(run_dir)
    ids, _ = get_vocabulary(vocabulary)
    need_instances = any(m in metrics for m in ("ap", "ap50"))
    if need_instances:
        require_final_top1_scores(run_dir)
    need_semantic = "miou" in metrics
    confs, states, sources = {}, {}, []
    config = run_dir / "resolved_config.yaml"
    settings = {}
    if config.is_file():
        import yaml
        settings = yaml.safe_load(config.read_text()).get("data", {})
        configured = settings.get("vocabulary")
        if configured is not None and configured != vocabulary:
            raise ValueError(f"{config}: vocabulary {configured!r} differs from {vocabulary!r}")
        sources.append(_source_metadata(config))
    scannetpp_classes = settings.get("scannetpp_instance_classes", 84)
    cache = run_dir / "aggregate/per_scene_confusion.npz"
    if need_semantic and cache.is_file():
        with np.load(cache, allow_pickle=False) as a:
            missing = {"class_ids", "vocabulary"} - set(a.files)
            if missing:
                raise ValueError(f"{cache}: missing required semantic metadata {sorted(missing)}")
            saved = tuple(str(s) for s in a["scenes"])
            counts = a["confusion"]
            if len(set(saved)) != len(saved) or set(saved) != set(scenes):
                raise ValueError(f"{cache}: scene IDs differ from the run's scene list")
            if counts.shape != (len(scenes), len(ids), len(ids) + 1) or counts.dtype.kind not in "iu" or np.any(counts < 0):
                raise ValueError(f"{cache}: wrong semantic confusion shape, dtype or counts")
            if not np.array_equal(a["class_ids"], ids):
                raise ValueError(f"{cache}: semantic classes differ from {vocabulary}")
            if a["vocabulary"].shape != () or a["vocabulary"].item() != vocabulary:
                raise ValueError(f"{cache}: vocabulary differs from {vocabulary}")
            confs = dict(zip(saved, counts))
        sources.append(_source_metadata(cache))
        need_semantic = False
    if need_semantic or need_instances:
        if prepared_root is None:
            raise ValueError("--prepared-root is required for instance matching or missing semantic confusion")
        jobs = [(str(run_dir), s, str(Path(prepared_root).resolve()), vocabulary, scannetpp_classes,
                 need_semantic, need_instances) for s in scenes]
        def collect(results):
            for i, (scene, conf, state) in enumerate(results, 1):
                if conf is not None:
                    confs[scene] = conf
                if state is not None:
                    states[scene] = state
                if progress:
                    progress(f"load {run_dir.name}", i, len(scenes))
        if workers == 1:
            collect(map(_scene_evidence, jobs))
        else:
            from ..runtime.workers import bounded_results, configure_worker, worker_environment
            with worker_environment(1), ProcessPoolExecutor(max_workers=min(workers, len(scenes)),
                    mp_context=mp.get_context("spawn"), initializer=configure_worker, initargs=(1,)) as pool:
                collect(bounded_results(pool, _scene_evidence, jobs, min(workers, len(scenes))))
        for s in scenes:
            d = run_dir / "scenes" / s
            if need_semantic:
                sources.append(_source_metadata(d / "semantic_predictions.npz"))
            if need_instances:
                sources.append(_source_metadata(d / "instance_predictions/instances.npz"))
                sources.append(_source_metadata(d / "partition.npz"))  # the masks' leaves
    evaluated_ids = get_semantic_eval_ids(vocabulary)
    data = DatasetEvidence(scenes, ids, np.stack([confs[s] for s in scenes]) if "miou" in metrics else None,
                           tuple(states[s] for s in scenes) if need_instances else None,
                           category_protocol(vocabulary, scannetpp_classes) if need_instances else None, evaluated_ids)
    _validate_evidence(data, metrics)
    provenance = {"run_dir": str(run_dir), "prepared_root": str(Path(prepared_root).resolve())
                  if prepared_root is not None else None, "vocabulary": vocabulary,
                  "instance_output": "Top-1 with saved predicted confidences",
                  "semantic_output": "eligible classes with nonempty union; abstentions count as misses",
                  "semantic_eligible_class_ids": evaluated_ids.tolist(),
                  "sources": sources}
    return data, provenance
