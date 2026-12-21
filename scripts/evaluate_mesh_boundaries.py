#!/usr/bin/env python3
"""Measure boundary F1 on the object pairs saved by evaluate_predicted_extents.py."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElementParseError
from scipy.spatial import cKDTree

from ov3d_refine.data.gt import load_gt
from ov3d_refine.data.prepared import prepared_asset
from ov3d_refine.evaluate.budget_run import read_top1
from ov3d_refine.evaluate.statistics import paired_object_interval
from ov3d_refine.runtime.cache import atomic_write


def candidate_edges(faces, leaves, gt_ids, evaluated):
    """Unique undirected mesh edges which could cross a proposal or GT boundary."""
    n = len(leaves)
    keys = []
    sides = [(j, (j + 1) % faces.shape[1]) for j in range(faces.shape[1])]
    if faces.shape[1] == 4:
        sides.append((0, 2))  # Same fan triangulation as the inference mesh reader.
    for i, j in sides:
        a, b = faces[:, i], faces[:, j]
        keep = (leaves[a] != leaves[b]) | (gt_ids[a] != gt_ids[b])
        if evaluated is not None:
            keep &= evaluated[a] & evaluated[b]
        a, b = a[keep], b[keep]
        keys.append(np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b))
    return np.divmod(np.unique(np.concatenate(keys)), n)


def boundary_f1(pred_points, gt_points, gt_tree, tolerance):
    """Harmonic mean of the two fractions of cut-edge midpoints within tolerance."""
    if not len(pred_points):
        return 0.0
    forward = gt_tree.query(pred_points)[0]
    backward = cKDTree(pred_points).query(gt_points)[0]
    precision = np.mean(forward <= tolerance)
    recall = np.mean(backward <= tolerance)
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0


def score_scene(job):
    scene, matches, run, prepared, vocabulary, scannetpp_classes, tolerance = job
    if not matches:
        return scene, []
    gt = load_gt(scene, prepared, vocabulary, scannetpp_instance_classes=scannetpp_classes)
    gt_ids = gt.instance_ids(vocabulary)
    masks, _, _ = read_top1(run / "scenes" / scene)
    path = prepared_asset(prepared, scene, "mesh.ply")
    try:
        mesh = PlyData.read(path, known_list_len={"face": {"vertex_indices": 3}})
    except PlyElementParseError:
        mesh = PlyData.read(path, known_list_len={"face": {"vertex_indices": 4}})
    xyz = np.column_stack([mesh["vertex"][axis] for axis in "xyz"])
    if len(xyz) != len(gt_ids) or len(xyz) != masks.num_vertices:
        raise ValueError(f"{scene}: mesh, annotation and proposal vertex counts differ")
    a, b = candidate_edges(mesh["face"]["vertex_indices"], masks.point_to_leaf, gt_ids, gt.eval_mask)
    midpoints = (xyz[a] + xyz[b]) * 0.5
    left, right = masks.point_to_leaf[a], masks.point_to_leaf[b]
    left_gt, right_gt = gt_ids[a], gt_ids[b]
    result = []
    for match in matches:
        gt_id = match["gt_id"]
        coords = midpoints[(left_gt == gt_id) ^ (right_gt == gt_id)]
        entry = {"gt_id": gt_id, "gt_cut_edges": len(coords)}
        if len(coords):
            tree = cKDTree(coords)
            scores = {}
            for name in ("anchor", "by_peak", "by_class"):
                row = match[name]
                if row not in scores:
                    inside = np.zeros(masks.num_leaves, bool)
                    inside[masks.leaves[masks.indptr[row]:masks.indptr[row + 1]]] = True
                    pred = midpoints[inside[left] ^ inside[right]]
                    scores[row] = boundary_f1(pred, coords, tree, tolerance)
                entry[name] = scores[row]
        result.append(entry)
    return scene, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extents", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tolerance-m", type=float, default=0.05)
    args = parser.parse_args()
    if args.workers < 1 or not np.isfinite(args.tolerance_m) or args.tolerance_m <= 0:
        parser.error("workers and tolerance must be positive")
    report = json.loads(args.extents.read_text())
    jobs = [(scene, data["matches"], Path(report["run"]), Path(report["prepared_root"]),
             report["vocabulary"], report.get("scannetpp_instance_classes", 84), args.tolerance_m)
            for scene, data in report["per_scene"].items()]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = dict(executor.map(score_scene, jobs))
    all_pairs = [pair for pairs in results.values() for pair in pairs]
    defined = [pair for pair in all_pairs if pair["gt_cut_edges"]]
    summary = {"matched_objects": len(all_pairs), "with_gt_boundary": len(defined)}
    for name in ("anchor", "by_peak", "by_class"):
        summary[name] = float(100 * np.mean([p[name] for p in defined])) if defined else None
    summary["delta_ci95_points"] = paired_object_interval({
        scene: [pair["by_class"] - pair["by_peak"] for pair in pairs if pair["gt_cut_edges"]]
        for scene, pairs in results.items()})
    output = {"extents": str(args.extents.resolve()), "tolerance_m": args.tolerance_m,
              "summary": summary, "per_scene": results}
    atomic_write(args.out, lambda f: f.write(json.dumps(output, allow_nan=False).encode()))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
