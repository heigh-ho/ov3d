"""Evaluate a complete fixed-pool extent validation run from its saved predictions."""
from __future__ import annotations

import json
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import load_config
from ..data.gt import load_gt
from ..data.labels import get_vocabulary
from ..predictions import read_output_task, read_partition, read_region_masks
from ..runtime.workers import worker_environment
from .extent import extent_scene, summarize_extent
from .instance import category_protocol, instance_metrics, match_scene
from .run_eval import _validate_replica_geometry


def _read_top1(archive, rows, class_ids, prefix=""):
    labels, scores = archive[prefix + "labels"], archive[prefix + "scores"]
    if (labels.shape != rows.shape or labels.dtype.kind not in "iu" or scores.shape != rows.shape
            or not np.isin(labels, np.append(class_ids, -1)).all()
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError(f"invalid {prefix}Top-1 labels or scores")
    return labels, scores


def _evaluate_scene(job):
    run_dir, scene, prepared, vocabulary, scannetpp_classes, task = job
    scene_dir = run_dir / "scenes" / scene
    point_to_leaf, num_leaves = read_partition(scene_dir / "partition.npz")
    gt = load_gt(scene, prepared, vocabulary, scannetpp_instance_classes=scannetpp_classes)
    if gt.num_vertices != len(point_to_leaf):
        raise ValueError(f"{scene}: vertex counts of predictions and GT differ")
    if vocabulary in ("replica51", "scannetpp100"):
        _validate_replica_geometry(scene_dir, scene, prepared, gt.num_vertices, vocabulary)
    protocol = category_protocol(vocabulary, scannetpp_classes)
    gt_ids = gt.instance_ids(vocabulary)
    path = scene_dir / "instance_predictions" / "instances.npz"
    with np.load(path, allow_pickle=False) as archive:
        required = {"ranking_class_scores", "pre_nms_scores", "dedup_indices", "dedup_labels", "dedup_scores",
                    "class_ids", "num_first_tier", "num_lifted", "final_instance_count"}
        if missing := required.difference(archive.files):
            raise ValueError(f"{path}: missing {sorted(missing)}; rerun inference with --extent-validation")
        if read_output_task(archive, path) != task:
            raise ValueError(f"{path}: task differs from the resolved configuration")
        class_ids = archive["class_ids"]
        if not np.array_equal(class_ids, get_vocabulary(vocabulary)[0]):
            raise ValueError(f"{path}: score columns differ from the benchmark vocabulary")
        masks = read_region_masks(archive, path, point_to_leaf, num_leaves)
        counts = [archive[key] for key in ("final_instance_count", "num_first_tier", "num_lifted")]
        if any(v.shape != () or v.dtype.kind not in "iu" or v < 0 for v in counts) or sum(counts) != len(masks):
            raise ValueError(f"{path}: proposal tier counts do not partition the pool")
        full = np.arange(len(masks))
        dedup = archive["dedup_indices"]
        if (dedup.ndim != 1 or dedup.dtype.kind not in "iu" or (len(full) and not len(dedup))
                or (len(dedup) and (dedup[0] < 0 or dedup[-1] >= len(masks)))
                or np.any(dedup[1:] <= dedup[:-1])):
            raise ValueError(f"{path}: invalid retained proposal indices")
        labels, scores = _read_top1(archive, full, class_ids)
        dedup_labels, dedup_scores = _read_top1(archive, dedup, class_ids, "dedup_")
        ranking = archive["ranking_class_scores"]
        pre_nms = archive["pre_nms_scores"]
        committed = (labels[:, None] >= 0) & (labels[:, None] == class_ids)
        if ranking.shape != committed.shape or pre_nms.shape != committed.shape:
            raise ValueError(f"{path}: expected one ranking and pre-NMS score per proposal and class")
        # Hold pre-NMS scores fixed while restricting eligibility to the actual Top-1
        # labels. Then rank those same labelled proposals by their output confidences.
        comparison = extent_scene(
            gt_ids, masks, protocol, int(counts[0]), class_ids,
            {"ranking_class": ranking, "max_class": ranking.max(axis=1),
             "pre_nms": pre_nms, "pre_nms_top1": np.where(committed, pre_nms, 0),
             "post_nms_top1": np.where(committed, scores[:, None], 0)},
            eval_mask=gt.eval_mask)
    states = {}
    for name, rows, classes, confidences in (("full", full, labels, scores),
                                              ("deduplicated", dedup, dedup_labels, dedup_scores)):
        valid = classes >= 0
        states[name] = match_scene(gt_ids, masks, classes[valid], confidences[valid], protocol,
                                   mask_indices=rows[valid], eval_mask=gt.eval_mask)
    comparison["num_retained"] = len(dedup)
    return scene, comparison, states


def evaluate_extents(run_dir: Path, workers: int = 1) -> dict:
    """Report ranked Top-1 AP and instance- and scene-weighted extent IoUs on one split."""
    run_dir = Path(run_dir)
    cfg = load_config(run_dir / "resolved_config.yaml")
    if not cfg["inference"]["extent_validation"]:
        raise ValueError(f"{run_dir}: rerun inference with --extent-validation to capture the full class scores")
    scenes = (run_dir / "split_manifest.csv").read_text().splitlines()[1:]
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError(f"{run_dir}: expected a nonempty split with distinct scenes")
    status = json.loads((run_dir / "status.json").read_text())
    if status.get("error") or status["pending"] or status["failed"] or set(status["done"]) != set(scenes):
        raise ValueError(f"{run_dir}: inference on the requested split is incomplete")
    if workers < 1:
        raise ValueError("workers must be positive")
    vocabulary = cfg["data"]["vocabulary"]
    scannetpp_classes = cfg["data"]["scannetpp_instance_classes"]
    jobs = [(run_dir, s, cfg["paths"]["prepared_root"], vocabulary, scannetpp_classes, cfg["inference"]["task"])
            for s in scenes]
    if workers == 1:
        results = list(map(_evaluate_scene, jobs))
    else:
        with worker_environment(1), ProcessPoolExecutor(min(workers, len(scenes)),
                                                       mp_context=mp.get_context("spawn")) as pool:
            results = list(pool.map(_evaluate_scene, jobs))
    comparisons = {s: comp for s, comp, _ in results}
    ap = {}
    protocol = category_protocol(vocabulary, scannetpp_classes)
    for name in ("full", "deduplicated"):
        metrics = instance_metrics({s: states[name] for s, _, states in results}, protocol)
        ap[name] = {key: 100 * metrics[key] if np.isfinite(metrics[key]) else None
                    for key in ("ap", "ap50", "ap25")}
    ap["deduplicated_minus_full"] = {
        key: ap["deduplicated"][key] - value if value is not None and ap["deduplicated"][key] is not None else None
        for key, value in ap["full"].items()}
    summary = summarize_extent(comparisons)
    out = {
        "vocabulary": vocabulary, "scenes": scenes, "extent_iou": summary,
        "assignment": "eligible completed mask -> highest positive IoU with an eligible GT; ties by lowest GT ID",
        "selection": "GT class held fixed within each assigned candidate group; score ties by first proposal row",
        "pre_nms_top1": "original pre-NMS score restricted to proposals committed to the target class by Top-1",
        "deduplication": "completed leaf sets shared by multiple tiers; keep highest pre-NMS peak, "
                         "ties by first row; rerun joint Top-1 NMS, then apply semantic agreement",
        "num_proposals": sum(c["num_proposals"] for c in comparisons.values()),
        "num_retained": sum(c["num_retained"] for c in comparisons.values()),
        "top1_ap_points": ap, "per_object": {s: c["objects"] for s, c in comparisons.items()},
        "per_scene_pool_counts": {s: {k: c[k] for k in ("num_proposals", "num_retained")}
                                  for s, c in comparisons.items()},
    }
    aggregate = run_dir / "aggregate"
    aggregate.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=aggregate, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(out, stream, allow_nan=False, separators=(",", ":"))
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(aggregate / "extent_validation.json")
    return out
