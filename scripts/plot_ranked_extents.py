"""Compare fixed-label and joint Top-1 matches or show conflicting labels in the joint list."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from string import ascii_lowercase

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from plyfile import PlyData

from ov3d_refine.data.gt import load_gt
from ov3d_refine.data.labels import get_vocabulary
from ov3d_refine.data.prepared import prepared_asset
from ov3d_refine.evaluate.budget_run import read_top1
from ov3d_refine.evaluate.instance import category_protocol, ranked_prediction_rows


def _mask_and_iou(masks, row, target, valid):
    start, end = masks.indptr[row:row + 2]
    selected = np.isin(masks.point_to_leaf, masks.leaves[start:end]) & valid
    return selected, np.count_nonzero(target & selected) / np.count_nonzero(target | selected)


def _joint_pair(gt_id, target, valid, entry, predictions, other_row, names, protocol):
    """Show the budgeted match alongside a conflicting prediction from the complete ranking."""
    masks, labels, scores = predictions
    counts = np.bincount(masks.point_to_leaf[valid], minlength=masks.num_leaves)
    cumulative = np.r_[0, np.cumsum(counts[masks.leaves])]
    sizes = np.diff(cumulative[masks.indptr])
    rows = ranked_prediction_rows(labels, scores, sizes, protocol.class_ids, protocol.min_region_size)
    if not np.array_equal(rows[:len(entry["rows"])], entry["rows"]):
        raise ValueError("Complete joint ranking disagrees with the budget report")
    match = next((m for m in entry["matches"] if m["gt_id"] == gt_id), None)
    if (match is None or match["row"] not in rows or labels[match["row"]] != gt_id // 1000
            or other_row not in rows or labels[other_row] == gt_id // 1000):
        raise ValueError(f"GT {gt_id}: expected a match and a differently labelled prediction")
    for row in (match["row"], other_row):
        rank = int(np.flatnonzero(rows == row)[0]) + 1
        selected, iou = _mask_and_iou(masks, row, target, valid)
        if iou <= 0.5 or (row == match["row"] and (rank != match["rank"] or not np.isclose(iou, match["iou"]))):
            raise ValueError(f"GT {gt_id}: inconsistent rank or overlap for row {row}")
        yield selected, f"Rank {rank} · {names[labels[row]]}\nIoU {iou:.3f} · row {row}"


def _matched_mask(gt_id, target, valid, entry, predictions):
    masks, labels, scores = predictions
    match = next((m for m in entry["matches"] if m["gt_id"] == gt_id), None)
    if match is None:
        return np.zeros_like(target), "No match at IoU > 0.50"
    rank, row = match["rank"], match["row"]
    if (not 1 <= rank <= len(entry["rows"]) or entry["rows"][rank - 1] != row
            or not 0 <= row < len(masks) or labels[row] != gt_id // 1000):
        raise ValueError(f"GT {gt_id}: archived proposal row, label or rank differs from the report")
    selected, iou = _mask_and_iou(masks, row, target, valid)
    if not np.isclose(iou, match["iou"]):
        raise ValueError(f"GT {gt_id}: measured IoU of row {row} differs from the report")
    return selected, f"Rank {rank} · row {row}\nIoU {iou:.3f} · score {scores[row]:.3g}"


def _load_scene(report, scene, methods):
    vocabulary = report["vocabulary"]
    root = report["prepared_root"]
    ground_truth = load_gt(scene, root, vocabulary,
                           scannetpp_instance_classes=report.get("scannetpp_instance_classes", 84))
    gt_ids = ground_truth.instance_ids(vocabulary)
    valid = ground_truth.eval_mask if ground_truth.eval_mask is not None else np.ones(len(gt_ids), bool)
    vertices = PlyData.read(str(prepared_asset(root, scene, "mesh.ply")))["vertex"]
    if len(vertices) != len(gt_ids):
        raise ValueError(f"{scene}: mesh and GT vertex counts differ")
    xyz = np.column_stack([vertices[k] for k in ("x", "y", "z")])
    # All three columns share an orthographic camera and per-object scale.
    xy = np.column_stack(((xyz[:, 0] - xyz[:, 1]) / np.sqrt(2),
                          (2 * xyz[:, 2] - xyz[:, 0] - xyz[:, 1]) / np.sqrt(6)))
    predictions = {m: read_top1(Path(report[f"{m}_run"]) / "scenes" / scene) for m in methods}
    if any(masks.num_vertices != len(gt_ids) for masks, _, _ in predictions.values()):
        raise ValueError(f"{scene}: prediction and GT vertex counts differ")
    return xy, gt_ids, valid, predictions


def render(report_path: Path, scenes: list[str], budget: int, ids: list[int], output: Path, *,
           panel: bool = False, other_rows: list[int] | None = None) -> None:
    report = json.loads(report_path.read_text())
    if len(scenes) == 1:
        scenes = scenes * len(ids)
    if not ids or len(scenes) != len(ids) or len(set(zip(scenes, ids))) != len(ids):
        raise ValueError("Specify one scene for all objects or a scene per object, with distinct scene/ID pairs")
    for scene in scenes:
        if scene not in report["per_scene"] or str(budget) not in report["per_scene"][scene]["budgets"]:
            raise ValueError(f"No evaluation for scene {scene}, budget {budget}")
    names = dict(zip(*get_vocabulary(report["vocabulary"])))
    protocol = category_protocol(report["vocabulary"], report.get("scannetpp_instance_classes", 84))
    if other_rows is not None and len(other_rows) != len(ids):
        raise ValueError("Specify one conflicting prediction row per GT ID")
    if panel and other_rows is None and len(ids) > len(ascii_lowercase):
        raise ValueError("Lettered panels support at most 26 rows")
    height = 2.7 * len(ids) + .23 if panel else 2.35 * len(ids) + 1.15
    figure = Figure(figsize=(8.0, height))
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(ids), 3, squeeze=False)
    if other_rows is None:
        headings = ("Fixed-label soft-NMS", "Joint Top-1 NMS")
        methods = ("fixed", "joint")
        title = f"Ranked Top-1 outputs   ·   Budget {budget} per scene"
    else:
        headings = ("Matched label", "Conflicting label")
        methods = ("joint",)
        title = "Joint Top-1 outputs   ·   Complete ranking"
    for ax, heading in zip(axes[0], ("Ground truth", *headings)):
        ax.set_title(heading, fontsize=14 if panel else 11)
    hit, extra, missed = "#00877b", "#d55e00", "#a4b0bd"
    last_scene = None
    for index, (panels, scene, gt_id) in enumerate(zip(axes, scenes, ids)):
        if scene != last_scene:
            xy, gt_ids, valid, predictions = _load_scene(report, scene, methods)
            last_scene = scene
        result = report["per_scene"][scene]["budgets"][str(budget)]
        target = (gt_ids == gt_id) & valid
        if not target.any() or gt_id <= 0 or gt_id // 1000 not in names:
            raise ValueError(f"{scene}: unknown GT object {gt_id}")
        prefix = f"({ascii_lowercase[index]}) " if panel and other_rows is None else ""
        masks = [(target, f"{prefix}{scene} · {names[gt_id // 1000]}\nGT {gt_id}")]
        if other_rows is None:
            masks.extend(_matched_mask(gt_id, target, valid, result[m], predictions[m]) for m in methods)
        else:
            masks.extend(_joint_pair(gt_id, target, valid, result["joint"], predictions["joint"],
                                     other_rows[index], names, protocol))
        extent = xy[np.logical_or.reduce([mask for mask, _ in masks])]
        lo, hi = extent.min(axis=0), extent.max(axis=0)
        center = (lo + hi) / 2
        radius = max(float((hi - lo).max()) * .54, .01)
        for ax, (selected, label) in zip(panels, masks):
            for indices, color in ((target & ~selected, missed), (selected & ~target, extra),
                                   (selected & target, hit)):
                points = xy[indices]
                ax.scatter(points[:, 0], points[:, 1], s=0.65, c=color, linewidths=0, rasterized=True)
            ax.set(xlim=(center[0] - radius, center[0] + radius), ylim=(center[1] - radius, center[1] + radius),
                   aspect="equal", xticks=[], yticks=[])
            ax.set_frame_on(False)
            ax.set_xlabel(label, fontsize=12 if panel else 9)
    if panel:
        figure.subplots_adjust(left=.02, right=.98, top=1 - .36 / height, bottom=.53 / height,
                               hspace=.32, wspace=.08)
    else:
        patches = [Patch(color=color, label=text) for color, text in
                   ((hit, "Target / overlap"), (extra, "Extra"), (missed, "Missed"))]
        figure.suptitle(title, fontsize=13)
        figure.legend(handles=patches, loc="lower center", ncol=3, frameon=False, fontsize=9)
        figure.subplots_adjust(left=.02, right=.98, top=1 - .73 / height, bottom=.84 / height, hspace=.45)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--scene", nargs="+", required=True, help="one shared scene, or one scene per GT ID")
    parser.add_argument("--budget", required=True, type=int)
    parser.add_argument("--gt-id", type=int, nargs="+", required=True, help="encoded benchmark instance IDs")
    parser.add_argument("--other-row", type=int, nargs="+",
                        help="show each joint match alongside this conflicting row from the complete joint ranking")
    parser.add_argument("--panel", action="store_true", help="Letter rows and omit the title and legend for a composite figure")
    parser.add_argument("--out", required=True, type=Path, help="PDF or PNG output path")
    args = parser.parse_args()
    render(args.report, args.scene, args.budget, args.gt_id, args.out, panel=args.panel, other_rows=args.other_row)
