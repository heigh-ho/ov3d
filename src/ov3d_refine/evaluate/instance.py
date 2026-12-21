from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from ..data.labels import get_instance_classes
from ..predictions import RegionMasks
from .semantic import class_index

OVERLAPS = np.append(np.arange(0.5, 0.95, 0.05), 0.25)
MIN_REGION_SIZE = 100
_O25 = np.isclose(OVERLAPS, 0.25)
_O50 = np.isclose(OVERLAPS, 0.5)


def ranked_prediction_rows(labels, scores, sizes, class_ids, min_size=MIN_REGION_SIZE) -> np.ndarray:
    """Eligible submitted rows in decreasing confidence, ties resolved by original row."""
    labels, scores, sizes = np.asarray(labels), np.asarray(scores), np.asarray(sizes)
    if (sizes.ndim != 1 or labels.shape != sizes.shape or labels.dtype.kind not in "iu"
            or scores.shape != sizes.shape or scores.dtype.kind not in "iuf"
            or not np.isfinite(scores).all() or (scores < 0).any()):
        raise ValueError("expected one integer label and finite nonnegative score per proposal")
    eligible = np.flatnonzero(np.isin(labels, class_ids) & (sizes >= min_size))
    return eligible[np.argsort(-scores[eligible].astype(np.float64), kind="stable")]


@dataclass(frozen=True)
class InstanceProtocol:
    name: str
    vocabulary: str
    class_ids: np.ndarray
    class_names: tuple[str, ...]
    class_agnostic: bool = False
    min_region_size: int = MIN_REGION_SIZE

    @property
    def eval_class_ids(self) -> np.ndarray:
        return np.array([1], np.int64) if self.class_agnostic else self.class_ids


def _instance_protocol(vocabulary: str, scannetpp_instance_classes: int, class_agnostic: bool) -> InstanceProtocol:
    ids, names = get_instance_classes(vocabulary, scannetpp_instance_classes=scannetpp_instance_classes)
    kind = "class_agnostic" if class_agnostic else "category"
    suffix = "_all_classes" if vocabulary == "scannetpp100" and scannetpp_instance_classes == 100 else ""
    return InstanceProtocol(f"{kind}_{vocabulary}{suffix}", vocabulary, ids, tuple(names), class_agnostic)


def category_protocol(vocabulary: str, scannetpp_instance_classes: int = 84) -> InstanceProtocol:
    return _instance_protocol(vocabulary, scannetpp_instance_classes, False)


def class_agnostic_protocol(vocabulary: str = "scannet20", scannetpp_instance_classes: int = 84) -> InstanceProtocol:
    return _instance_protocol(vocabulary, scannetpp_instance_classes, True)


@dataclass
class SceneMatchState:
    entry_oc: np.ndarray
    entry_true: np.ndarray
    entry_score: np.ndarray
    hard_fn: np.ndarray
    has_gt: np.ndarray
    has_pred: np.ndarray
    counts: dict[str, int] = field(default_factory=dict)


# Vertex chunks bound the scratch space of the per-vertex GT lookup.
_MASK_CHUNK_VERTICES = 1 << 16


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The concatenation of arange(lo[i], hi[i]) over i."""
    count = hi - lo
    return np.repeat(lo - (np.cumsum(count) - count), count) + np.arange(count.sum())


def _mask_statistics(masks: RegionMasks, rows: np.ndarray, gt_of_vertex: np.ndarray,
                     void: np.ndarray, num_gt: int, eval_mask: np.ndarray | None
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertex counts (size, per GT instance, void) of each mask in ``rows`` among the evaluated vertices.

    A mask is the disjoint union of its leaves' vertices, so each count is the exact integer sum of its leaves'.
    """
    leaf_of = masks.point_to_leaf
    if eval_mask is not None:
        leaf_of, gt_of_vertex, void = leaf_of[eval_mask], gt_of_vertex[eval_mask], void[eval_mask]
    num_leaves = masks.num_leaves
    leaf_size = np.bincount(leaf_of, minlength=num_leaves)
    leaf_void = np.bincount(leaf_of[void], minlength=num_leaves)
    in_gt = gt_of_vertex >= 0
    pairs, pair_count = np.unique(leaf_of[in_gt].astype(np.int64) * num_gt + gt_of_vertex[in_gt],
                                  return_counts=True)  # (leaf, GT instance) pairs, sorted by leaf
    pair_leaf, pair_gt = np.divmod(pairs, max(num_gt, 1))
    # (row position, leaf) of every leaf of the selected masks
    lo, hi = masks.indptr[rows], masks.indptr[rows + 1]
    member_row = np.repeat(np.arange(len(rows)), hi - lo)
    member = masks.leaves[_ranges(lo, hi)]
    sizes = np.zeros(len(rows), np.int64)
    np.add.at(sizes, member_row, leaf_size[member])
    void_intersections = np.zeros(len(rows), np.int64)
    np.add.at(void_intersections, member_row, leaf_void[member])
    first = np.searchsorted(pair_leaf, np.arange(num_leaves + 1))  # the pairs of leaf l: first[l]:first[l + 1]
    lo, hi = first[member], first[member + 1]
    take = _ranges(lo, hi)
    intersections = np.zeros((len(rows), num_gt), np.int64)
    np.add.at(intersections, (np.repeat(member_row, hi - lo), pair_gt[take]), pair_count[take])
    return sizes, intersections, void_intersections


def match_scene(gt_ids: np.ndarray, masks: RegionMasks, labels: np.ndarray, scores: np.ndarray,
                protocol: InstanceProtocol, *, mask_indices: np.ndarray | None = None,
                eval_mask: np.ndarray | None = None) -> SceneMatchState:
    """Match predictions without expanding repeated label hypotheses over vertices.

    ``mask_indices`` maps label/score rows to spatial mask rows. ``eval_mask``
    removes vertices before sizes and overlaps are counted.
    """
    gt_ids = np.asarray(gt_ids, dtype=np.int64)
    if gt_ids.ndim != 1:
        raise ValueError(f"gt_ids must be a vertex vector, got shape {gt_ids.shape}")
    n = gt_ids.shape[0]
    if masks.num_vertices != n:
        raise ValueError(f"masks cover {masks.num_vertices} vertices, the GT {n}")
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if labels.shape != scores.shape:
        raise ValueError("labels and scores must have one entry per prediction")
    if mask_indices is None:
        if len(masks) != labels.shape[0]:
            raise ValueError("masks, labels and scores must have one entry per prediction")
        mask_indices = np.arange(len(labels), dtype=np.int64)
    else:
        indices = np.asarray(mask_indices)
        if indices.ndim != 1 or len(indices) != len(labels) or (indices.size and indices.dtype.kind not in "iu"):
            raise ValueError("mask_indices must be an integer vector with one entry per prediction")
        if indices.size and (indices.min() < 0 or indices.max() >= len(masks)):
            raise ValueError("mask_indices contains an out-of-range spatial mask index")
        mask_indices = indices.astype(np.int64, copy=False)
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask, dtype=bool)
        if eval_mask.shape != (n,):
            raise ValueError(f"eval_mask must have shape ({n},), got {eval_mask.shape}")
    if not np.isfinite(scores).all():
        raise ValueError("prediction scores must be finite")
    valid_ids = protocol.class_ids
    num_c, num_o, min_size = len(protocol.eval_class_ids), len(OVERLAPS), protocol.min_region_size

    evaluated_gt = gt_ids if eval_mask is None else gt_ids[eval_mask]
    uniq, gt_vc = np.unique(evaluated_gt, return_counts=True)
    keep = (uniq != 0) & np.isin(uniq // 1000, valid_ids)
    gt_inst, gt_vc = uniq[keep], gt_vc[keep]
    gt_cls = np.zeros(len(gt_inst), np.int64) if protocol.class_agnostic else class_index(gt_inst // 1000, valid_ids)
    # Encoded ID 0 is void even when class 0 (ScanNet++ wall) is eligible.
    void = (gt_ids == 0) | ~np.isin(gt_ids // 1000, valid_ids)
    del evaluated_gt

    # The lookup stays one-dimensional. In particular, never create H x N
    # hypothesis masks or nonzero coordinates over an entire mask matrix.
    g_of_v = np.full(n, -1, np.int64)
    for start in range(0, n, _MASK_CHUNK_VERTICES):
        stop = min(start + _MASK_CHUNK_VERTICES, n)
        in_gt = np.isin(gt_ids[start:stop], gt_inst)
        g_of_v[start:stop][in_gt] = np.searchsorted(gt_inst, gt_ids[start:stop][in_gt])
    source_rows, row_index = np.unique(mask_indices, return_inverse=True)
    spatial_size, spatial_inter, spatial_void = _mask_statistics(
        masks, source_rows, g_of_v, void, len(gt_inst), eval_mask)
    vc_all = spatial_size[row_index]
    pred_cls = np.zeros(len(labels), np.int64) if protocol.class_agnostic else class_index(labels, valid_ids)
    in_classes = pred_cls < num_c
    use = np.flatnonzero(in_classes & (vc_all >= min_size))
    counts = {"num_predictions": int(len(labels)),
              "invalid_instances": 0 if protocol.class_agnostic else int((labels == -1).sum()),
              "unevaluated_label": int((~in_classes & (labels != -1)).sum()),
              "too_small": int((in_classes & (vc_all < min_size)).sum()),
              "evaluated": int(len(use)),
              "gt_instances": int((gt_vc >= min_size).sum())}
    pc, pvc = pred_cls[use], vc_all[use].astype(np.float64)
    conf = scores[use]
    inter = spatial_inter[row_index[use]]
    inter[pc[:, None] != gt_cls[None, :]] = 0
    void_inter = spatial_void[row_index[use]]

    has_gt = np.zeros(num_c, bool)
    has_pred = np.zeros(num_c, bool)
    hard_fn = np.zeros((num_o, num_c), np.int64)
    e_oc, e_true, e_score = [], [], []
    for c in np.union1d(gt_cls, pc):
        P = np.flatnonzero(pc == c)
        Gall = np.flatnonzero(gt_cls == c)
        qual = gt_vc[Gall] >= min_size
        has_gt[c], has_pred[c] = qual.any(), len(P) > 0
        ii = inter[np.ix_(P, Gall)].astype(np.float64)
        iou = ii / (gt_vc[Gall][None, :] + pvc[P][:, None] - ii)
        ignored = void_inter[P] + ii[:, ~qual].sum(axis=1)
        frac_ignored = ignored / pvc[P]
        for o, th in enumerate(OVERLAPS):
            hit = iou > th
            visited = np.zeros(len(P), bool)
            tp_s, fp_s = [], []
            for j in np.flatnonzero(qual):
                cand = np.flatnonzero(hit[:, j] & ~visited)
                if len(cand) == 0:
                    hard_fn[o, c] += 1
                    continue
                s = conf[P[cand]]
                k = int(np.argmax(s))
                visited[cand[0]] = True
                tp_s.append(s[k])
                fp_s.extend(np.delete(s, k))
            unmatched = ~hit.any(axis=1) & (frac_ignored <= th)
            fp_s.extend(conf[P[unmatched]])
            m = len(tp_s) + len(fp_s)
            e_oc.append(np.full(m, o * num_c + c, np.int64))
            e_true.append(np.r_[np.ones(len(tp_s)), np.zeros(len(fp_s))])
            e_score.append(np.asarray(tp_s + list(fp_s), np.float64))
    cat = (lambda xs, dt: np.concatenate(xs).astype(dt) if xs else np.zeros(0, dt))
    return SceneMatchState(cat(e_oc, np.int64), cat(e_true, np.float64), cat(e_score, np.float64),
                           hard_fn, has_gt, has_pred, counts)


def _ap_ar(true: np.ndarray, score: np.ndarray, scene: np.ndarray, weights: np.ndarray, hard_fn: np.ndarray,
           has_gt: np.ndarray, has_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = weights.shape[0]
    ap = np.full(r, np.nan)
    ar = np.full(r, np.nan)
    ap[has_gt] = ar[has_gt] = 0.0
    todo = np.flatnonzero(has_gt & has_pred)
    if len(true) == 0 or len(todo) == 0:
        return ap, ar
    w = weights[todo]
    order = np.argsort(score, kind="stable")
    score, true, ew = score[order], true[order], w[:, scene[order]]
    first = np.flatnonzero(np.r_[True, score[1:] != score[:-1]])
    cw, ct = np.cumsum(ew, axis=1), np.cumsum(ew * true, axis=1)
    n_w, n_t = cw[:, -1:], ct[:, -1:]
    before_w = np.where(first > 0, cw[:, first - 1], 0.0)
    before_t = np.where(first > 0, ct[:, first - 1], 0.0)
    tp = n_t - before_t
    fp = (n_w - before_w) - tp
    fn = before_t + hard_fn[todo, None]
    nonempty = tp + fp > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(nonempty, tp / np.where(nonempty, tp + fp, 1.0), 1.0)
        rec = np.where(nonempty, tp / (tp + fn), 0.0)
    prec = np.concatenate([prec, np.ones((len(todo), 1))], axis=1)
    rec = np.concatenate([rec, np.zeros((len(todo), 1))], axis=1)
    rc = np.concatenate([rec[:, :1], rec, np.zeros((len(todo), 1))], axis=1)
    step = (rc[:, :-2] - rc[:, 2:]) / 2.0
    has_entries = n_w[:, 0] > 0
    ap[todo] = np.where(has_entries, (prec * step).sum(axis=1), 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ar[todo] = np.where(has_entries, n_t[:, 0] / (n_t[:, 0] + hard_fn[todo]), 0.0)
    return ap, ar


def ap_matrix(states: Sequence[SceneMatchState], protocol: InstanceProtocol,
              weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if not states:
        raise ValueError("no scenes to evaluate")
    s_n = len(states)
    w = np.ones((1, s_n)) if weights is None else np.asarray(weights, dtype=np.float64)
    num_c, num_o = len(protocol.eval_class_ids), len(OVERLAPS)
    oc = np.concatenate([st.entry_oc for st in states])
    true = np.concatenate([st.entry_true for st in states])
    score = np.concatenate([st.entry_score for st in states])
    scene = np.repeat(np.arange(s_n), [len(st.entry_oc) for st in states])
    present = (w > 0).astype(np.int64)
    has_gt = present @ np.stack([st.has_gt for st in states]).astype(np.int64) > 0
    has_pred = present @ np.stack([st.has_pred for st in states]).astype(np.int64) > 0
    hard_fn = w @ np.stack([st.hard_fn.reshape(-1) for st in states]).astype(np.float64)
    order = np.argsort(oc, kind="stable")
    bounds = np.searchsorted(oc[order], np.arange(num_c * num_o + 1))
    ap = np.empty((len(w), num_c, num_o))
    ar = np.empty((len(w), num_c, num_o))
    for o in range(num_o):
        for c in range(num_c):
            k = o * num_c + c
            sel = order[bounds[k]:bounds[k + 1]]
            ap[:, c, o], ar[:, c, o] = _ap_ar(true[sel], score[sel], scene[sel], w, hard_fn[:, k],
                                              has_gt[:, c], has_pred[:, c])
    return ap, ar


def _nanmean(x: np.ndarray, axis) -> np.ndarray:
    n = np.isfinite(x).sum(axis=axis)
    with np.errstate(invalid="ignore"):
        return np.where(n > 0, np.nansum(x, axis=axis) / np.maximum(n, 1), np.nan)


def summarize(ap: np.ndarray, ar: np.ndarray, protocol: InstanceProtocol,
              splits: Mapping[str, np.ndarray] | None = None) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, x in (("ap", ap), ("ar", ar)):
        out[name] = _nanmean(x[..., ~_O25], axis=(-2, -1))
        out[f"{name}50"] = _nanmean(x[..., _O50], axis=(-2, -1))
        out[f"{name}25"] = _nanmean(x[..., _O25], axis=(-2, -1))
        out[f"class_{name}"] = x[..., ~_O25].mean(axis=-1)
        out[f"class_{name}50"] = x[..., _O50][..., 0]
        out[f"class_{name}25"] = x[..., _O25][..., 0]
    out["num_classes"] = np.isfinite(out["class_ap"]).sum(axis=-1)
    ids = protocol.eval_class_ids
    for split, split_ids in (splits or {}).items():
        sel = np.isin(ids, split_ids)
        for key in ("ap", "ap50", "ap25"):
            out[f"{key}_{split}"] = _nanmean(out[f"class_{key}"][..., sel], axis=-1)
        out[f"num_classes_{split}"] = np.isfinite(out["class_ap"][..., sel]).sum(axis=-1)
    return out


def instance_metrics(states: Mapping[str, SceneMatchState], protocol: InstanceProtocol,
                     splits: Mapping[str, np.ndarray] | None = None) -> dict:
    ap, ar = ap_matrix(list(states.values()), protocol)
    sm = summarize(ap[0], ar[0], protocol, None if protocol.class_agnostic else splits)
    scalar = {k: (int(v) if k.startswith("num_") else float(v)) for k, v in sm.items() if np.ndim(v) == 0}
    per_class = {int(cid): {k[len("class_"):]: float(sm[k][i]) for k in sm if k.startswith("class_")}
                 for i, cid in enumerate(protocol.eval_class_ids)}
    counts: dict[str, int] = {}
    for st in states.values():
        for k, v in st.counts.items():
            counts[k] = counts.get(k, 0) + v
    return {"protocol": protocol.name, "num_scenes": len(states), **scalar, "per_class": per_class,
            "prediction_counts": counts, "overlaps": [float(t) for t in OVERLAPS]}


def _write_mask(path: Path, mask: np.ndarray) -> None:
    lines = np.stack([mask.astype(np.uint8) + ord("0"), np.full(len(mask), ord("\n"), np.uint8)], axis=1)
    path.write_bytes(lines.tobytes())


def export_gt_ids(path: str | Path, gt_ids: np.ndarray) -> None:
    Path(path).write_text("".join(f"{int(x)}\n" for x in np.asarray(gt_ids, dtype=np.int64)))


def export_scene_predictions(pred_dir: str | Path, scene_id: str, masks: np.ndarray, labels: np.ndarray,
                             scores: np.ndarray, class_agnostic: bool = False) -> Path:
    pred_dir = Path(pred_dir)
    masks = np.asarray(masks, dtype=bool)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(labels) != len(scores) or (masks.size and (masks.ndim != 2 or masks.shape[0] != len(labels))):
        raise ValueError(f"masks {masks.shape} must be (I, N) with one label and score per row "
                         f"({len(labels)} labels, {len(scores)} scores)")
    (pred_dir / "pred_mask").mkdir(parents=True, exist_ok=True)
    lines = []
    for k in range(masks.shape[0]):
        if not class_agnostic and labels[k] == -1:
            continue
        rel = f"pred_mask/{scene_id}_{k}.txt"
        _write_mask(pred_dir / rel, masks[k])
        lines.append(f"{rel} {1 if class_agnostic else int(labels[k])} {float(scores[k])!r}\n")
    out = pred_dir / f"{scene_id}.txt"
    out.write_text("".join(lines))
    return out
