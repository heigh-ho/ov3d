from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

import numpy as np

from .semantic import confusion, miou

_COUNT_KEYS = ("valid_vertices", "majority_vertices", "leaves_with_valid", "mixed_leaves", "vertices_in_mixed_leaves")


def leaf_majority(point_to_leaf: np.ndarray, labels: np.ndarray, num_leaves: int,
                  valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    point_to_leaf = np.asarray(point_to_leaf, dtype=np.int64)
    labels = np.asarray(labels, dtype=np.int64)
    sel = np.ones(labels.shape, bool) if valid is None else np.asarray(valid, bool)
    leaf, lab = point_to_leaf[sel], labels[sel]
    maj = np.full(num_leaves, -1, np.int64)
    maj_cnt = np.zeros(num_leaves, np.int64)
    n_valid = np.bincount(leaf, minlength=num_leaves)
    n_distinct = np.zeros(num_leaves, np.int64)
    if leaf.size:
        lo = lab.min()
        span = int(lab.max() - lo) + 1
        key, cnt = np.unique(leaf * span + (lab - lo), return_counts=True)
        k_leaf, k_lab = key // span, key % span + lo
        n_distinct = np.bincount(k_leaf, minlength=num_leaves)
        order = np.lexsort((k_lab, -cnt, k_leaf))
        first = order[np.r_[True, k_leaf[order[1:]] != k_leaf[order[:-1]]]]
        maj[k_leaf[first]] = k_lab[first]
        maj_cnt[k_leaf[first]] = cnt[first]
    return maj, maj_cnt, n_valid, n_distinct


def _purity_counts(point_to_leaf: np.ndarray, labels: np.ndarray, valid: np.ndarray, num_leaves: int) -> dict:
    _, maj_cnt, n_valid, n_distinct = leaf_majority(point_to_leaf, labels, num_leaves, valid)
    mixed = n_distinct >= 2
    return {"valid_vertices": int(n_valid.sum()), "majority_vertices": int(maj_cnt.sum()),
            "leaves_with_valid": int((n_valid > 0).sum()), "mixed_leaves": int(mixed.sum()),
            "vertices_in_mixed_leaves": int(n_valid[mixed].sum())}


def _purity_ratios(c: Mapping[str, int]) -> dict:
    div = (lambda a, b: a / b if b > 0 else float("nan"))
    purity = div(c["majority_vertices"], c["valid_vertices"])
    return {**{k: int(c[k]) for k in _COUNT_KEYS}, "purity": purity, "majority_error": 1.0 - purity,
            "frac_mixed_leaves": div(c["mixed_leaves"], c["leaves_with_valid"]),
            "frac_vertices_in_mixed_leaves": div(c["vertices_in_mixed_leaves"], c["valid_vertices"])}


def partition_purity(point_to_leaf: np.ndarray, gt_semantic: np.ndarray, gt_instance: np.ndarray,
                     num_leaves: int | None = None) -> dict[str, dict]:
    n_leaves = int(np.max(point_to_leaf)) + 1 if num_leaves is None else int(num_leaves)
    gt_semantic, gt_instance = np.asarray(gt_semantic), np.asarray(gt_instance)
    return {"semantic": _purity_ratios(_purity_counts(point_to_leaf, gt_semantic, gt_semantic >= 0, n_leaves)),
            "instance": _purity_ratios(_purity_counts(point_to_leaf, gt_instance, gt_instance > 0, n_leaves))}


def merge_purity(per_scene: Iterable[Mapping[str, Mapping]]) -> dict[str, dict]:
    tot: dict[str, Counter] = {"semantic": Counter(), "instance": Counter()}
    for d in per_scene:
        for kind in tot:
            tot[kind].update({k: d[kind][k] for k in _COUNT_KEYS})
    return {kind: _purity_ratios({k: c[k] for k in _COUNT_KEYS}) for kind, c in tot.items()}


def gt_majority_labels(point_to_leaf: np.ndarray, gt_semantic: np.ndarray, num_leaves: int | None = None) -> np.ndarray:
    n_leaves = int(np.max(point_to_leaf)) + 1 if num_leaves is None else int(num_leaves)
    gt_semantic = np.asarray(gt_semantic, dtype=np.int64)
    maj, *_ = leaf_majority(point_to_leaf, gt_semantic, n_leaves, gt_semantic >= 0)
    return maj[np.asarray(point_to_leaf, dtype=np.int64)]


def gt_majority_confusion(point_to_leaf: np.ndarray, gt_semantic: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    return confusion(gt_semantic, gt_majority_labels(point_to_leaf, gt_semantic), class_ids)


def gt_majority_miou(point_to_leaf: np.ndarray, gt_semantic: np.ndarray, class_ids: np.ndarray,
                     splits: Mapping[str, np.ndarray] | None = None) -> dict:
    return miou(gt_majority_confusion(point_to_leaf, gt_semantic, class_ids), class_ids, splits)
