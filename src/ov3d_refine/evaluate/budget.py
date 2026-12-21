"""Evaluate submitted one-label-per-mask lists at per-scene budgets."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ..predictions import RegionMasks
from .instance import InstanceProtocol, _mask_statistics, instance_metrics, match_scene, ranked_prediction_rows


def _rank(labels, scores, sizes, protocol):
    return ranked_prediction_rows(labels, scores, sizes, protocol.class_ids, protocol.min_region_size)


def _geometry_clusters(masks, leaf_size, sizes, min_size):
    """Connected components of the all-tier graph at vertex IoU >= 19/20.

    Only geometries meeting the benchmark size cutoff can enter this graph.
    Weighted sparse products count intersections without expanding vertex masks.
    """
    from scipy.sparse import coo_matrix, csr_matrix
    from scipy.sparse.csgraph import connected_components

    rows = np.flatnonzero(sizes >= min_size)
    membership = csr_matrix((np.ones(len(masks.leaves), np.int64), masks.leaves, masks.indptr),
                            shape=(len(masks), masks.num_leaves))[rows]
    weighted = membership.multiply(leaf_size).tocsr()
    transpose = membership.T.tocsr()
    sources, targets = [], []
    for start in range(0, len(rows), 128):
        intersections = (weighted[start:start + 128] @ transpose).tocoo()
        i, j = intersections.row + start, intersections.col
        union = sizes[rows[i]] + sizes[rows[j]] - intersections.data
        hit = (i < j) & (20 * intersections.data >= 19 * union)
        sources.extend(i[hit])
        targets.extend(j[hit])
    graph = coo_matrix((np.ones(len(sources), bool), (sources, targets)), shape=(len(rows), len(rows)))
    _, groups = connected_components(graph, directed=False)
    clusters = np.full(len(masks), -1, dtype=np.int64)
    clusters[rows] = groups
    return clusters


def _greedy_class_agnostic_nms(masks, leaf_size, sizes, order, threshold):
    """Keep a confidence-ranked mask iff its vertex IoU with every kept mask is < threshold."""
    n = len(order)
    if n == 0:
        return order
    from scipy.sparse import csr_matrix

    membership = csr_matrix((np.ones(len(masks.leaves), np.int64), masks.leaves, masks.indptr),
                            shape=(len(masks), masks.num_leaves))[order]
    weighted = membership.multiply(leaf_size).tocsr()
    transpose = membership.T.tocsr()
    ordered_sizes = sizes[order].astype(np.float64)
    suppressed_by = [[] for _ in range(n)]
    for start in range(0, n, 256):
        inter = (weighted[start:start + 256] @ transpose).tocoo()
        i, j = inter.row + start, inter.col
        upper = i < j
        if not np.any(upper):
            continue
        i, j, data = i[upper], j[upper], inter.data[upper].astype(np.float64)
        union = ordered_sizes[i] + ordered_sizes[j] - data
        hit = data >= threshold * union
        for a, b in zip(i[hit].tolist(), j[hit].tolist()):
            suppressed_by[a].append(b)
    alive = np.ones(n, dtype=bool)
    kept = []
    for i in range(n):
        if not alive[i]:
            continue
        kept.append(i)
        for j in suppressed_by[i]:
            alive[j] = False
    return order[np.asarray(kept, dtype=np.int64)]


def _match_origin_counts(joint_matches, fixed_matches, joint_rows, masks, leaf_size, sizes,
                         joint_labels, fixed_labels, class_ids):
    """Decompose joint-only TP50 matches by prior-rank overlap and fixed-label origin."""
    from scipy.sparse import csr_matrix

    fixed_gts = {m["gt_id"] for m in fixed_matches}
    joint_only = [m for m in joint_matches if m["gt_id"] not in fixed_gts]
    fixed_only_count = sum(1 for m in fixed_matches if m["gt_id"] not in {x["gt_id"] for x in joint_matches})
    stats = {
        "joint_only_total": len(joint_only),
        "fixed_only_total": fixed_only_count,
        "prev_iou_ge_95": 0,
        "prev_iou_75_95": 0,
        "prev_iou_50_75": 0,
        "prev_iou_lt_50": 0,
        "overlap50_diff_class": 0,
        "overlap50_same_class": 0,
        "distinct_f_same_label": 0,
        "distinct_f_non_instance": 0,
        "distinct_f_other_instance": 0,
        "overlap50_f_same_label": 0,
        "overlap50_f_non_instance": 0,
        "overlap50_f_other_instance": 0,
    }
    if not joint_only:
        return stats
    n = len(joint_rows)
    membership = csr_matrix((np.ones(len(masks.leaves), np.int64), masks.leaves, masks.indptr),
                            shape=(len(masks), masks.num_leaves))[joint_rows]
    weighted = membership.multiply(leaf_size).tocsr()
    inter = (weighted @ membership.T).toarray().astype(np.float64)
    s = sizes[joint_rows].astype(np.float64)
    union = s[:, None] + s[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        ious = np.where(union > 0, inter / union, 0.0)
    inst_set = {int(c) for c in class_ids}
    for m in joint_only:
        pos = m["rank"] - 1
        row = m["row"]
        if pos > 0:
            prev = ious[:pos, pos]
            best = int(np.argmax(prev))
            max_iou = float(prev[best])
        else:
            best, max_iou = -1, 0.0
        if max_iou >= 0.95:
            stats["prev_iou_ge_95"] += 1
        elif max_iou >= 0.75:
            stats["prev_iou_75_95"] += 1
        elif max_iou >= 0.50:
            stats["prev_iou_50_75"] += 1
        else:
            stats["prev_iou_lt_50"] += 1
        fl, jl = int(fixed_labels[row]), int(joint_labels[row])
        origin = "f_same_label" if fl == jl else ("f_non_instance" if fl not in inst_set else "f_other_instance")
        if max_iou < 0.50:
            stats["distinct_" + origin] += 1
        else:
            stats["overlap50_" + origin] += 1
            if int(joint_labels[joint_rows[best]]) != jl:
                stats["overlap50_diff_class"] += 1
            else:
                stats["overlap50_same_class"] += 1
    return stats


def _mask_ious(gt_ids, masks, rows, protocol, eval_mask):
    ids, counts = np.unique(gt_ids if eval_mask is None else gt_ids[eval_mask], return_counts=True)
    eligible = (ids != 0) & np.isin(ids // 1000, protocol.class_ids) & (counts >= protocol.min_region_size)
    ids, counts = ids[eligible], counts[eligible]
    assigned = np.isin(gt_ids, ids)
    index = np.full(len(gt_ids), -1, np.int64)
    index[assigned] = np.searchsorted(ids, gt_ids[assigned])
    sizes, intersects, _ = _mask_statistics(masks, rows, index, ~assigned, len(ids), eval_mask)
    return ids, intersects / (sizes[:, None] + counts - intersects)


def _match_ranked(rows, labels, unique_rows, gt, ious):
    """At strict IoU > 0.5 a spatial mask can match at most one disjoint GT."""
    claimed = set()
    matches = []
    for rank, (row, pos) in enumerate(zip(rows, np.searchsorted(unique_rows, rows)), 1):
        candidates = np.flatnonzero((ious[pos] > 0.5) & (gt // 1000 == labels[row]))
        if len(candidates):
            j = int(candidates[0])
            if j not in claimed:
                claimed.add(j)
                matches.append({"rank": rank, "row": int(row), "gt_id": int(gt[j]), "iou": float(ious[pos, j])})
    return matches


def _changed_extents(joint_matches, fixed_matches, masks, leaf_size):
    """Compare exact masks on evaluated vertices, including equal-IoU extent changes."""
    fixed = {m["gt_id"]: m["row"] for m in fixed_matches}

    def evaluated_leaves(row):
        leaves = masks.leaves[masks.indptr[row]:masks.indptr[row + 1]]
        return leaves[leaf_size[leaves] > 0]

    changed = []
    for match in joint_matches:
        gt, row = match["gt_id"], match["row"]
        if gt in fixed and row != fixed[gt]:
            if not np.array_equal(evaluated_leaves(row), evaluated_leaves(fixed[gt])):
                changed.append(gt)
    return sorted(changed)


def budget_scene(gt_ids: np.ndarray, masks: RegionMasks, protocol: InstanceProtocol,
                 joint_labels: np.ndarray, joint_scores: np.ndarray,
                 fixed_labels: np.ndarray, fixed_scores: np.ndarray, budgets: Sequence[int],
                 *, independent: tuple[np.ndarray, np.ndarray] | None = None,
                 eval_mask: np.ndarray | None = None, one_per_geometry_cluster: bool = False,
                 class_agnostic_nms_iou: float | None = None,
                 include_complete: bool = False) -> tuple[dict, dict]:
    """Compare joint and fixed rankings using the original paired interface."""
    predictions = {"joint": (joint_labels, joint_scores), "fixed": (fixed_labels, fixed_scores)}
    if independent is not None:
        predictions["independent"] = independent
    return evaluate_ranked_scene(gt_ids, masks, protocol, predictions, budgets,
                                 eval_mask=eval_mask, one_per_geometry_cluster=one_per_geometry_cluster,
                                 class_agnostic_nms_iou=class_agnostic_nms_iou, include_complete=include_complete)


def evaluate_ranked_scene(gt_ids: np.ndarray, masks: RegionMasks, protocol: InstanceProtocol,
                          predictions: Mapping[str, tuple[np.ndarray, np.ndarray]], budgets: Sequence[int],
                          *, eval_mask: np.ndarray | None = None, one_per_geometry_cluster: bool = False,
                          class_agnostic_nms_iou: float | None = None,
                          include_complete: bool = False) -> tuple[dict, dict]:
    """Return selected original mask rows, their TP50 matches, and dataset AP evidence.

    All rankings use exactly the same spatial pool. After benchmark eligibility
    filtering, take confidence-ranked prefixes of the same length.
    Selection uses only the predicted class, score and mask size on the evaluation
    mesh. The smallest available count caps every list if any runs short.
    """
    if not predictions:
        raise ValueError("budget evaluation requires at least one prediction list")
    if protocol.class_agnostic:
        raise ValueError("budget evaluation requires an instance-category protocol")
    if one_per_geometry_cluster and class_agnostic_nms_iou is not None:
        raise ValueError("one_per_geometry_cluster and class_agnostic_nms_iou are mutually exclusive")
    if class_agnostic_nms_iou is not None and not (0.0 < float(class_agnostic_nms_iou) <= 1.0):
        raise ValueError("class_agnostic_nms_iou must be in (0, 1]")
    budgets = tuple(budgets)
    if (not budgets and not include_complete) or any(
            isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 1
            for k in budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("budgets must be distinct positive integers")
    gt_ids = np.asarray(gt_ids)
    if gt_ids.shape != (masks.num_vertices,) or gt_ids.dtype.kind not in "iu":
        raise ValueError("GT must provide one encoded integer instance ID per vertex")
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask)
        if eval_mask.shape != gt_ids.shape or eval_mask.dtype.kind != "b":
            raise ValueError("eval_mask must provide one boolean per vertex")
    leaves = masks.point_to_leaf if eval_mask is None else masks.point_to_leaf[eval_mask]
    leaf_size = np.bincount(leaves, minlength=masks.num_leaves)
    cumulative = np.r_[0, np.cumsum(leaf_size[masks.leaves])]
    sizes = np.diff(cumulative[masks.indptr])
    predictions = {name: (np.asarray(labels), np.asarray(scores)) for name, (labels, scores) in predictions.items()}
    ranks = {name: _rank(labels, scores, sizes, protocol) for name, (labels, scores) in predictions.items()}
    if one_per_geometry_cluster:
        clusters = _geometry_clusters(masks, leaf_size, sizes, protocol.min_region_size)
        for name, rows in ranks.items():
            _, first = np.unique(clusters[rows], return_index=True)
            ranks[name] = rows[np.sort(first)]
    elif class_agnostic_nms_iou is not None:
        th = float(class_agnostic_nms_iou)
        for name, rows in ranks.items():
            ranks[name] = _greedy_class_agnostic_nms(masks, leaf_size, sizes, rows, th)
    paired = "joint" in predictions and "fixed" in predictions
    deduplicated = one_per_geometry_cluster or class_agnostic_nms_iou is not None
    available = min(map(len, ranks.values()))
    max_count = min(max(budgets), available) if budgets else 0
    if include_complete:
        unique_rows = np.unique(np.concatenate([rows for rows in ranks.values()]))
        match_limits = {name: len(order) for name, order in ranks.items()}
    else:
        unique_rows = np.unique(np.concatenate([rows[:max_count] for rows in ranks.values()]))
        match_limits = {name: max_count for name in ranks}
    gt, ious = _mask_ious(gt_ids, masks, unique_rows, protocol, eval_mask)
    matches = {name: _match_ranked(order[:match_limits[name]], predictions[name][0], unique_rows, gt, ious)
               for name, order in ranks.items()}
    swapped = {}
    if paired and deduplicated:
        # Keep the selected masks and rank positions even when the alternative
        # label is ineligible. Swapping labels must never open a replacement slot.
        swapped = {anchor: _match_ranked(ranks[anchor][:match_limits[anchor]], predictions[other][0],
                                         unique_rows, gt, ious)
                   for anchor, other in (("joint", "fixed"), ("fixed", "joint"))}
    result = {"num_gt": len(gt), "eligible": {name: len(rows) for name, rows in ranks.items()}, "budgets": {}}
    states = {}
    limits = {str(budget): min(int(budget), available) for budget in budgets}
    if include_complete:
        limits["complete"] = None
    for key, count in limits.items():
        entry, evidence = {"retained": count}, {}
        for name, (labels, scores) in predictions.items():
            chosen = ranks[name][:count]
            entry[name] = {"rows": chosen.tolist(), "matches": [m for m in matches[name] if m["rank"] <= len(chosen)]}
            if count is None:
                entry[name]["count"] = len(chosen)
            if name in swapped:
                entry[name]["swapped_label_matches"] = [m for m in swapped[name] if m["rank"] <= len(chosen)]
            # Keep the dataset evaluator's native proposal order for its internal
            # matching. Confidence scores still define its global PR curve.
            rows = np.sort(chosen)
            evidence[name] = match_scene(gt_ids, masks, labels[rows], scores[rows], protocol,
                                         mask_indices=rows, eval_mask=eval_mask)
        if paired:
            entry["changed_mask_gt_ids"] = _changed_extents(entry["joint"]["matches"], entry["fixed"]["matches"],
                                                            masks, leaf_size)
        if paired and not deduplicated and count is not None:
            entry["match_origin"] = _match_origin_counts(
                entry["joint"]["matches"], entry["fixed"]["matches"], ranks["joint"][:count],
                masks, leaf_size, sizes, predictions["joint"][0], predictions["fixed"][0], protocol.class_ids)
        result["budgets"][key] = entry
        states[key] = evidence
    return result, states


def _points(values):
    return float(100 * np.mean(values)) if len(values) else None


def summarize_budget(scenes: Mapping[str, tuple[dict, dict]], protocol: InstanceProtocol) -> dict:
    """Pool benchmark AP across scenes and compare the extents of the same detected GTs."""
    if not scenes:
        raise ValueError("budget evaluation requires at least one scene")
    per_scene = {scene: value[0] for scene, value in scenes.items()}
    first = next(iter(per_scene.values()))
    keys = first["budgets"].keys()
    methods = first["eligible"].keys()
    paired = "joint" in methods and "fixed" in methods
    if any(entry["budgets"].keys() != keys for entry in per_scene.values()):
        raise ValueError("each scene must use the same budgets")
    if any(entry["eligible"].keys() != methods for entry in per_scene.values()):
        raise ValueError("each scene must use the same NMS methods")
    num_gt = sum(entry["num_gt"] for entry in per_scene.values())
    summaries = {}
    for key in keys:
        records = {scene: record["budgets"][key] for scene, record in per_scene.items()}
        is_complete = key == "complete"
        summary = {"num_gt": num_gt, "num_scenes": len(scenes)}
        if not is_complete:
            summary["num_predictions_per_variant"] = sum(r["retained"] for r in records.values())
            summary["num_scenes_below_budget"] = sum(r["retained"] < int(key) for r in records.values())
        by_object = {}
        for name in methods:
            states = {scene: evidence[key][name] for scene, (_, evidence) in scenes.items()}
            metrics = instance_metrics(states, protocol)
            by_object[name] = {(scene, match["gt_id"]): match["iou"]
                               for scene, r in records.items() for match in r[name]["matches"]}
            n = len(by_object[name])
            metric_keys = ("ap", "ap50", "ap25") if is_complete else ("ap", "ap50")
            summary[name] = {
                **{m: float(100 * metrics[m]) if np.isfinite(metrics[m]) else None for m in metric_keys},
                "matched_count": n, "recall50": 100 * n / num_gt if num_gt else None,
                "matched_mean_iou": _points(list(by_object[name].values()))}
            if is_complete:
                summary[name]["mean_predictions_per_scene"] = float(
                    np.mean([r[name]["count"] for r in records.values()]))
                for split_key in ("head_ap", "common_ap", "tail_ap"):
                    if split_key in metrics and np.isfinite(metrics[split_key]):
                        summary[name][split_key] = float(100 * metrics[split_key])
            if "swapped_label_matches" in next(iter(records.values()))[name]:
                swapped_count = sum(len(r[name]["swapped_label_matches"]) for r in records.values())
                summary[name].update(swapped_label_count=swapped_count,
                                     swapped_label_recall50=100 * swapped_count / num_gt if num_gt else None)
        if paired:
            shared = sorted(by_object["joint"].keys() & by_object["fixed"].keys())
            joint = [by_object["joint"][obj] for obj in shared]
            fixed = [by_object["fixed"][obj] for obj in shared]
            summary["shared"] = {"count": len(shared), "joint_mean_iou": _points(joint),
                                 "changed_mask_count": sum(len(r["changed_mask_gt_ids"]) for r in records.values()),
                                 "fixed_mean_iou": _points(fixed), "delta_iou": _points(np.subtract(joint, fixed))}
            if "match_origin" in next(iter(records.values())):
                origin_keys = next(iter(records.values()))["match_origin"].keys()
                summary["match_origin"] = {k: sum(r["match_origin"][k] for r in records.values()) for k in origin_keys}
            joint_ap, fixed_ap = summary["joint"]["ap"], summary["fixed"]["ap"]
            summary["delta_ap"] = joint_ap - fixed_ap if joint_ap is not None and fixed_ap is not None else None
        summaries[key] = summary
    matching = ("class-correct one-to-one at strictly greater than 0.50 IoU; the highest-ranked matching "
                "prediction claims each GT")
    if paired:
        matching += ("; shared IoUs compare the same GT IDs across both lists; "
                     "changed masks differ on at least one evaluated vertex")
    return {"protocol": protocol.name, "budgets": summaries, "per_scene": per_scene,
            "selection": "descending submitted Top-1 confidence, ties by original mask row; benchmark instance "
                         "classes and minimum vertex size after evaluation masking; all prefixes are truncated "
                         "to the minimum of the budget and every method's eligible count",
            "matching": matching,
            "units": "pooled AP, recall and IoU in percentage points; per-scene match IoU in [0,1]"}
