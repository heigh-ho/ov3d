"""Compare two extent selectors on the same confidence-ranked, predicted anchors.

Run on a completed joint Top-1 split saved with --extent-validation:
    python scripts/evaluate_predicted_extents.py --run-dir RUN/base --out REPORT.json

Object-weighted mean IoUs are conditional on class-correct anchors matching GT at
IoU > 0.5. Each GT is counted once, even if a new extent falls below 0.5 IoU.
Intervals are percentile intervals from 10,000 paired resamples of rooms (ScanNet rescans stay together).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from ov3d_refine.data.gt import load_gt
from ov3d_refine.data.labels import get_vocabulary
from ov3d_refine.evaluate.budget import _mask_ious, _match_ranked, _rank
from ov3d_refine.evaluate.budget_run import _completed_run
from ov3d_refine.evaluate.instance import category_protocol
from ov3d_refine.evaluate.run_eval import _validate_replica_geometry
from ov3d_refine.evaluate.statistics import paired_object_interval
from ov3d_refine.predictions import read_output_task, read_partition, read_region_masks
from ov3d_refine.runtime.cache import atomic_write
from ov3d_refine.runtime.workers import worker_environment


def select_extents(masks, labels, confidences, scores, class_ids, protocol, eval_mask, budget, overlap):
    """Choose both extents before any GT instance masks or labels are consulted."""
    evaluated = masks.point_to_leaf if eval_mask is None else masks.point_to_leaf[eval_mask]
    leaf_size = np.bincount(evaluated, minlength=masks.num_leaves)
    incidence = csr_matrix((np.ones(len(masks.leaves), dtype=np.int64), masks.leaves, masks.indptr),
                           shape=(len(masks), masks.num_leaves))
    sizes = incidence @ leaf_size
    anchors = _rank(labels, confidences, sizes, protocol)[:budget]
    if scores.shape != (len(masks), len(class_ids)) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("Expected one finite non-negative ranking score per proposal and class")
    if not len(anchors):
        return [], leaf_size
    # Count vertices, not leaves. Keep the same minimum-size criterion for the two selectors.
    intersection = (incidence[anchors].multiply(leaf_size) @ incidence.T).toarray()
    unions = sizes[anchors, None] + sizes[None, :] - intersection
    neighbours = (intersection >= overlap * unions) & (sizes[None, :] >= protocol.min_region_size)
    peak = scores.max(axis=1)
    columns = {int(label): i for i, label in enumerate(class_ids)}
    choices = []
    for anchor, near in zip(anchors, neighbours):
        rows = np.flatnonzero(near)
        col = columns[int(labels[anchor])]
        # Scores tie in original proposal order. Keep the anchor if all scores
        # for its predicted label are zero (no class-conditioned evidence).
        target = scores[rows, col]
        by_class = rows[target.argmax()] if target.max() > 0 else anchor
        by_peak = rows[peak[rows].argmax()] if peak[rows].max() > 0 else anchor
        choices.append({"anchor": int(anchor), "class_id": int(labels[anchor]),
                        "neighbours": len(rows), "by_peak": int(by_peak), "by_class": int(by_class),
                        "class_fallback": bool(target.max() == 0)})
    return choices, leaf_size


def evaluate_scene(job):
    run, scene, prepared, vocabulary, scannetpp_classes, task, budget, overlap = job
    directory = run / "scenes" / scene
    vertices, n_leaves = read_partition(directory / "partition.npz")
    path = directory / "instance_predictions" / "instances.npz"
    with np.load(path, allow_pickle=False) as archive:
        if read_output_task(archive, path) != task:
            raise ValueError(f"{path}: unexpected output task")
        masks = read_region_masks(archive, path, vertices, n_leaves)
        labels, conf = archive["labels"], archive["scores"]
        scores, class_ids = archive["ranking_class_scores"], archive["class_ids"]
    if not np.array_equal(get_vocabulary(vocabulary)[0], class_ids):
        raise ValueError(f"{path}: score columns differ from benchmark vocabulary")
    gt = load_gt(scene, prepared, vocabulary, scannetpp_instance_classes=scannetpp_classes)
    if gt.num_vertices != len(vertices):
        raise ValueError(f"{path}: different GT vertex count")
    if vocabulary in ("scannetpp100", "replica51"):
        _validate_replica_geometry(directory, scene, prepared, gt.num_vertices, vocabulary)
    protocol = category_protocol(vocabulary, scannetpp_classes)
    choices, leaf_size = select_extents(masks, labels, conf, scores, class_ids, protocol,
                                         gt.eval_mask, budget, overlap)
    anchors = np.array([c["anchor"] for c in choices], dtype=np.int64)
    rows = np.unique(np.array([[c[k] for k in ("anchor", "by_peak", "by_class")] for c in choices],
                              dtype=np.int64))
    gt_ids, ious = _mask_ious(gt.instance_ids(vocabulary), masks, rows, protocol, gt.eval_mask)
    matches = _match_ranked(anchors, labels, rows, gt_ids, ious)

    def evaluated_leaves(row):
        leaves = masks.leaves[masks.indptr[row]:masks.indptr[row + 1]]
        return leaves[leaf_size[leaves] > 0]

    for match in matches:
        c = choices[match["rank"] - 1]
        j = np.searchsorted(gt_ids, match["gt_id"])
        match.update(c)
        for k in ("by_peak", "by_class"):
            match[k + "_iou"] = float(ious[np.searchsorted(rows, c[k]), j])
        match["different_masks"] = not np.array_equal(evaluated_leaves(c["by_class"]), evaluated_leaves(c["by_peak"]))
    return scene, {"num_anchors": len(anchors), "num_gt": len(gt_ids), "matches": matches}


def summarize(per_scene):
    objects = [match for s in per_scene.values() for match in s["matches"]]
    result = {"scenes": len(per_scene), "anchors": sum(s["num_anchors"] for s in per_scene.values()),
              "eligible_gt": sum(s["num_gt"] for s in per_scene.values()), "matched": len(objects),
              "different_masks": sum(m["different_masks"] for m in objects),
              "class_fallbacks": sum(m["class_fallback"] for m in objects)}
    for key in ("iou", "by_peak_iou", "by_class_iou"):
        result[key + "_points"] = float(100 * np.mean([m[key] for m in objects])) if objects else None
    deltas = np.array([m["by_class_iou"] - m["by_peak_iou"] for m in objects])
    result.update(improved=int((deltas > 0).sum()), worse=int((deltas < 0).sum()),
                  delta_points=float(100 * deltas.mean()) if objects else None)
    result["delta_ci95_points"] = paired_object_interval({
        scene: [m["by_class_iou"] - m["by_peak_iou"] for m in data["matches"]]
        for scene, data in per_scene.items()})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--budget", type=int, default=100)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.budget < 1 or not 0 < args.overlap <= 1 or args.workers < 1:
        parser.error("expected positive budget and workers, and overlap in (0, 1]")
    run = args.run_dir.resolve()
    cfg, scenes, detector = _completed_run(run, joint=True)
    prepared = Path(args.prepared_root or cfg["paths"]["prepared_root"]).resolve()
    vocabulary = cfg["data"]["vocabulary"]
    scannetpp_classes = cfg["data"]["scannetpp_instance_classes"]
    jobs = [(run, s, prepared, vocabulary, scannetpp_classes, cfg["inference"]["task"], args.budget, args.overlap)
            for s in scenes]
    with worker_environment(1), ProcessPoolExecutor(min(args.workers, len(scenes)),
                                                   mp_context=mp.get_context("spawn")) as pool:
        per_scene = dict(pool.map(evaluate_scene, jobs))
    report = {"run": str(run), "vocabulary": vocabulary, "detector": detector, "prepared_root": str(prepared),
              "budget": args.budget, "neighbour_min_iou": args.overlap, "summary": summarize(per_scene),
              "per_scene": per_scene}
    if vocabulary == "scannetpp100":
        report["scannetpp_instance_classes"] = scannetpp_classes
    atomic_write(args.out, lambda f: f.write(json.dumps(report, allow_nan=False, separators=(",", ":")).encode()))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
