"""Measure extent selection while holding the proposal pool and target class fixed.

Each spatial proposal is assigned to its highest-IoU eligible GT instance if
their intersection is positive (ties use the smallest encoded GT id). Scores
never affect this assignment. The uniform baseline averages over proposal
rows, including repeated extents, as in the exported inference pool. The
unrestricted geometry oracles may choose the same proposal for several GTs.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ..predictions import RegionMasks
from .instance import InstanceProtocol, _mask_statistics


def extent_scene(gt_ids: np.ndarray, masks: RegionMasks, protocol: InstanceProtocol,
                 final_instance_count: int, class_ids: np.ndarray,
                 class_scores: Mapping[str, np.ndarray], *, eval_mask: np.ndarray | None = None) -> dict:
    """Compare the same object's candidates using IoU and supplied per-class scores.

    Matrix score columns follow `class_ids` (dataset ids). A score vector
    supplies the same proposal ranking for every target class. The first
    `final_instance_count` mask rows are the completed final-stage segments.
    Both proposal and GT sizes are tested after excluding masked vertices.
    Exports with no candidate/positive score yield row None and IoU 0.
    """
    gt_ids = np.asarray(gt_ids)
    if gt_ids.shape != (masks.num_vertices,) or gt_ids.dtype.kind not in "iu":
        raise ValueError("gt_ids must provide an encoded integer instance id per vertex")
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask)
        if eval_mask.shape != gt_ids.shape or eval_mask.dtype.kind != "b":
            raise ValueError("eval_mask must provide one boolean per vertex")
    if not isinstance(final_instance_count, (int, np.integer)) or not 0 <= final_instance_count <= len(masks):
        raise ValueError("final_instance_count must index a prefix of the spatial proposal rows")
    if protocol.class_agnostic:
        raise ValueError("extent selection requires a category-aware instance protocol")
    class_ids = np.asarray(class_ids)
    if (class_ids.ndim != 1 or class_ids.dtype.kind not in "iu"
            or len(np.unique(class_ids)) != len(class_ids) or not np.isin(protocol.class_ids, class_ids).all()):
        raise ValueError("class_ids must list distinct score columns covering the instance protocol")
    if not class_scores:
        raise ValueError("at least one named matrix of class scores is required")
    scores = {name: np.asarray(matrix) for name, matrix in class_scores.items()}
    for name, matrix in scores.items():
        if (matrix.shape not in ((len(masks),), (len(masks), len(class_ids))) or matrix.dtype.kind not in "iuf"
                or not np.isfinite(matrix).all() or (matrix < 0).any()):
            raise ValueError(f"{name}: expected finite nonnegative scores of shape "
                             f"{(len(masks), len(class_ids))} or {(len(masks),)}")

    all_gt, sizes = np.unique(gt_ids if eval_mask is None else gt_ids[eval_mask], return_counts=True)
    keep = (all_gt != 0) & np.isin(all_gt // 1000, protocol.class_ids) & (sizes >= protocol.min_region_size)
    ids, gt_sizes = all_gt[keep], sizes[keep]
    result = {"score_names": list(scores), "num_proposals": len(masks), "objects": []}
    if not len(ids):
        return result

    # Sum exact intersections per spatial mask through the partition leaves. This
    # uses the same mask representation and vertex accounting as the AP evaluator.
    in_gt = np.isin(gt_ids, ids)
    gt_of_vertex = np.full(len(gt_ids), -1, dtype=np.int64)
    gt_of_vertex[in_gt] = np.searchsorted(ids, gt_ids[in_gt])
    mask_sizes, intersection, _ = _mask_statistics(
        masks, np.arange(len(masks)), gt_of_vertex, ~in_gt, len(ids), eval_mask)
    iou = intersection / (mask_sizes[:, None] + gt_sizes - intersection)
    owner = np.argmax(iou, axis=1)
    eligible_size = mask_sizes >= protocol.min_region_size
    columns = {int(class_id): col for col, class_id in enumerate(class_ids)}
    for j, gt_id in enumerate(ids):
        object_iou = iou[:, j]
        overlapping = np.flatnonzero(eligible_size & (object_iou > 0))
        rows = overlapping[owner[overlapping] == j]
        col = columns[int(gt_id) // 1000]
        target_scores = {name: value[:, col] if value.ndim == 2 else value for name, value in scores.items()}
        # rows are in export order, so all argmax ties use the smallest mask row.
        def oracle(candidates: np.ndarray) -> dict:
            if not len(candidates):
                return {"row": None, "iou": 0.0, "scores": {name: 0.0 for name in scores}}
            row = int(candidates[np.argmax(object_iou[candidates])])
            return {"row": row, "iou": float(object_iou[row]),
                    "scores": {name: float(value[row]) for name, value in target_scores.items()}}

        by_score = {}
        for name, value in target_scores.items():
            positive = rows[value[rows] > 0]
            row = int(positive[np.argmax(value[positive])]) if len(positive) else None
            by_score[name] = {"row": row, "score": float(value[row]) if row is not None else 0.0,
                              "iou": float(object_iou[row]) if row is not None else 0.0,
                              "positive_candidates": len(positive), "scored_oracle": oracle(positive)}
        result["objects"].append({
            "gt_id": int(gt_id), "class_id": int(gt_id) // 1000, "vertices": int(gt_sizes[j]),
            "candidate_count": len(rows), "pool_oracle": oracle(rows),
            "final_oracle": oracle(rows[rows < final_instance_count]),
            "unrestricted_pool_oracle": oracle(overlapping),
            "unrestricted_final_oracle": oracle(overlapping[overlapping < final_instance_count]),
            "uniform_mean_iou": float(object_iou[rows].mean()) if len(rows) else 0.0, "by_score": by_score,
        })
    return result


def _object_summary(objects: list[dict], score_names: list[str]) -> dict:
    """Means in [0, 1]. Every eligible GT instance is in each unconditional mean."""
    def mean(values):
        return float(np.mean(values)) if len(values) else None

    out: dict[str, Any] = {
        "num_gt": len(objects), "num_with_candidates": sum(o["candidate_count"] > 0 for o in objects),
        "num_with_multiple_candidates": sum(o["candidate_count"] > 1 for o in objects),
        "uniform_mean_iou": mean([o["uniform_mean_iou"] for o in objects]),
        "by_score": {},
    }
    for key in ("pool_oracle", "final_oracle", "unrestricted_pool_oracle", "unrestricted_final_oracle"):
        out[key + "_mean_iou"] = mean([o[key]["iou"] for o in objects])
    for name in score_names:
        selected = [o["by_score"][name] for o in objects]
        positive = [s for s in selected if s["positive_candidates"]]
        out["by_score"][name] = {
            "num_with_positive_score": len(positive),
            "selected_mean_iou": mean([s["iou"] for s in selected]),
            "scored_oracle_mean_iou": mean([s["scored_oracle"]["iou"] for s in selected]),
            "selected_mean_iou_given_positive": mean([s["iou"] for s in positive]),
            "scored_oracle_mean_iou_given_positive": mean([s["scored_oracle"]["iou"] for s in positive]),
            "oracle_regret_mean_iou": mean([o["pool_oracle"]["iou"] - o["by_score"][name]["iou"]
                                            for o in objects]),
        }
    if "ranking_class" in score_names and "max_class" in score_names:
        gains = [o["by_score"]["ranking_class"]["iou"] - o["by_score"]["max_class"]["iou"]
                 for o in objects]
        out["class_conditioning"] = {
            "mean_iou_gain": mean(gains), "num_improved": sum(g > 0 for g in gains),
            "num_equal": sum(g == 0 for g in gains), "num_worse": sum(g < 0 for g in gains),
        }
    return out


def summarize_extent(scenes: Mapping[str, dict]) -> dict:
    """Report object-weighted metrics, per-scene metrics, and equally weighted scene means."""
    if not scenes:
        raise ValueError("extent evaluation requires at least one scene")
    names = next(iter(scenes.values()))["score_names"]
    if any(set(scene["score_names"]) != set(names) for scene in scenes.values()):
        raise ValueError("extent score matrices must have the same names across scenes")
    per_scene = {key: _object_summary(value["objects"], names) for key, value in scenes.items()}
    pooled = _object_summary([o for scene in scenes.values() for o in scene["objects"]], names)
    nonempty = [metrics for metrics in per_scene.values() if metrics["num_gt"]]

    def scene_mean(key, name=None):
        values = [(m if name is None else m["by_score"][name])[key] for m in nonempty]
        values = [v for v in values if v is not None]
        return float(np.mean(values)) if values else None

    macro = {key: scene_mean(key) for key in pooled if key.endswith("_mean_iou")}
    macro["by_score"] = {name: {key: scene_mean(key, name) for key in pooled["by_score"][name]
                                if key != "num_with_positive_score"} for name in names}
    if "class_conditioning" in pooled:
        gains = [scene["class_conditioning"]["mean_iou_gain"] for scene in nonempty]
        macro["class_conditioning"] = {"mean_iou_gain": float(np.mean(gains)) if gains else None}
    return {"num_scenes": len(scenes), "num_scenes_with_gt": len(nonempty),
            "pooled": pooled, "scene_mean": macro, "per_scene": per_scene}
