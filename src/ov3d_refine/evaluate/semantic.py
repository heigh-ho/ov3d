from __future__ import annotations

from typing import Mapping

import numpy as np

from ..data.labels import VALID_CLASS_IDS_SCANNETPP_100


def class_index(labels: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    order = np.argsort(class_ids, kind="stable")
    srt = class_ids[order]
    pos = np.clip(np.searchsorted(srt, labels), 0, len(srt) - 1)
    return np.where(srt[pos] == labels, order[pos], len(class_ids)).astype(np.int64)


def confusion(gt: np.ndarray, pred: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    if gt.shape != pred.shape:
        raise ValueError(f"gt {gt.shape} and pred {pred.shape} differ (vertex count mismatch)")
    class_ids = np.asarray(class_ids, dtype=np.int64)
    c = class_ids.shape[0]
    row, col = class_index(gt, class_ids), class_index(pred, class_ids)
    valid = row < c
    flat = row[valid] * (c + 1) + col[valid]
    return np.bincount(flat, minlength=c * (c + 1)).reshape(c, c + 1).astype(np.int64)


def multilabel_top1_confusion(gt: np.ndarray, pred: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    """ScanNet++ Top-1: accept any GT label, otherwise use the first GT.

    Negative predictions use the existing abstention column and count as misses.
    The official evaluator requires nonnegative submission predictions.
    """
    gt, pred = np.asarray(gt, np.int64), np.asarray(pred, np.int64)
    if gt.ndim != 2 or not gt.shape[1] or pred.shape != (len(gt),):
        raise ValueError(f"expected GT (N, K) and predictions (N,), got {gt.shape}, {pred.shape}")
    valid = np.isin(gt, class_ids)
    hits = (gt == pred[:, None]) & valid
    slot = np.where(hits.any(axis=1), hits.argmax(axis=1), valid.argmax(axis=1))
    selected = gt[np.arange(len(gt)), slot]
    selected = np.where(valid.any(axis=1), selected, -1)
    return confusion(selected, pred, class_ids)


def scannetpp_official_top1_confusion(gt: np.ndarray, pred: np.ndarray, *,
                                      eval_mask: np.ndarray | None = None) -> np.ndarray:
    """Score a dense ScanNet++ v2 Top-1 submission in original mesh vertex order.

    The toolbox checks the full prediction before excluding anonymized vertices.
    On a hit it credits the matching GT class; on a miss it uses GT slot zero.
    Vertices with no benchmark GT class make no contribution.
    """
    gt, pred = np.asarray(gt), np.asarray(pred)
    if gt.ndim != 2 or gt.shape[1] == 0 or pred.shape != (len(gt),):
        raise ValueError(f"expected GT (N, K) and predictions (N,), got {gt.shape}, {pred.shape}")
    num_classes = len(VALID_CLASS_IDS_SCANNETPP_100)
    if pred.dtype.kind not in "iu" or np.any(pred < 0) or np.any(pred >= num_classes):
        raise ValueError("ScanNet++ official Top-1 requires an integer prediction in [0, 99] for every vertex")
    if gt.dtype.kind not in "iu":
        raise ValueError("ScanNet++ semantic GT must contain integer class IDs")
    keep = ((gt >= 0) & (gt < num_classes)).any(axis=1)
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask)
        if eval_mask.dtype.kind != "b" or eval_mask.shape != pred.shape:
            raise ValueError("ScanNet++ evaluation mask must be a boolean vector in mesh vertex order")
        keep &= eval_mask

    gt, pred = gt[keep], pred[keep].astype(np.int64, copy=False)
    matched = (gt == pred[:, None]).any(axis=1)
    target = np.where(matched, pred, gt[:, 0].astype(np.int64, copy=False))
    if np.any(target < 0) or np.any(target >= num_classes):
        raise ValueError("ScanNet++ semantic GT needs a valid first label at unmatched evaluated vertices")
    return np.bincount(target * num_classes + pred, minlength=num_classes**2).reshape(num_classes, num_classes)


def iou_counts(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = conf.shape[0]
    tp = np.diagonal(conf[:, :c]).astype(np.float64)
    return tp, conf.sum(axis=1).astype(np.float64), conf[:, :c].sum(axis=0).astype(np.float64)


def miou_from_counts(tp: np.ndarray, gt_count: np.ndarray, pred_count: np.ndarray, class_ids: np.ndarray,
                     splits: Mapping[str, np.ndarray] | None = None,
                     eval_class_ids: np.ndarray | None = None) -> dict:
    """Average over selected classes with nonempty union, including FP-only classes."""
    class_ids = np.asarray(class_ids, dtype=np.int64)
    denom = gt_count + pred_count - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(denom > 0, tp / np.where(denom > 0, denom, 1.0), np.nan)
    evaluated = denom > 0
    if eval_class_ids is not None:
        evaluated &= np.isin(class_ids, eval_class_ids)
    iou_eval = np.where(evaluated, iou, np.nan)

    def mean(sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = iou_eval[..., sel]
        n = np.isfinite(v).sum(axis=-1)
        with np.errstate(invalid="ignore"):
            return np.where(n > 0, np.nansum(v, axis=-1) / np.maximum(n, 1), np.nan), n

    out: dict = {}
    out["miou"], out["num_classes"] = mean(np.ones(class_ids.shape[0], bool))
    for name, ids in (splits or {}).items():
        out[f"miou_{name}"], out[f"num_classes_{name}"] = mean(np.isin(class_ids, ids))
    out["iou"] = iou
    out["evaluated"] = evaluated
    return out


def miou(conf: np.ndarray, class_ids: np.ndarray, splits: Mapping[str, np.ndarray] | None = None,
         eval_class_ids: np.ndarray | None = None) -> dict:
    tp, gt_count, pred_count = iou_counts(conf)
    m = miou_from_counts(tp, gt_count, pred_count, class_ids, splits, eval_class_ids)
    total = float(conf.sum())
    abstentions = conf[:, len(class_ids):].sum()
    out = {
        "miou": float(m["miou"]),
        "num_classes": int(m["num_classes"]),
        "per_class_iou": {int(k): float(v) for k, v in zip(class_ids, m["iou"])},
        "evaluated_class_ids": [int(k) for k, e in zip(class_ids, m["evaluated"]) if e],
        "num_valid_vertices": int(total),
        "abstain_fraction": float(abstentions / total) if total > 0 else float("nan"),
        "accuracy": float(tp.sum() / total) if total > 0 else float("nan"),
    }
    for name in splits or {}:
        out[f"miou_{name}"] = float(m[f"miou_{name}"])
        out[f"num_classes_{name}"] = int(m[f"num_classes_{name}"])
    return out
