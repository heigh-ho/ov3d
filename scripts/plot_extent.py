"""Plot evaluated proposal extents for selected GT objects, using the saved inference mask rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from plyfile import PlyData

from ov3d_refine.config import load_config
from ov3d_refine.data.gt import load_gt
from ov3d_refine.data.labels import get_vocabulary
from ov3d_refine.data.prepared import prepared_asset
from ov3d_refine.data.scannet import geometry_identity
from ov3d_refine.predictions import read_partition, read_region_masks


def _set_view(axes, points):
    low, high = points.min(axis=0), points.max(axis=0)
    center, half = (low + high) / 2, max(float((high - low).max()) * .55, .01)
    for ax in axes:
        ax.set(xlim=(center[0] - half, center[0] + half), ylim=(center[1] - half, center[1] + half),
               aspect='equal')


def render(run_dir: Path, scene: str, ids: list[int], output: Path, *, standalone: bool = True,
           peak_column: bool = False) -> None:
    report = json.loads((run_dir / 'aggregate' / 'extent_validation.json').read_text())
    if scene not in report['per_object']:
        raise ValueError(f'{scene} is absent from this extent evaluation')
    objects = {o['gt_id']: o for o in report['per_object'][scene]}
    if not ids or len(set(ids)) != len(ids) or set(ids) - objects.keys():
        raise ValueError(f'Choose distinct evaluated GT ids for {scene} from {sorted(objects)}')
    cfg = load_config(run_dir / 'resolved_config.yaml')
    vocabulary, root = cfg['data']['vocabulary'], cfg['paths']['prepared_root']
    gt = load_gt(scene, root, vocabulary, scannetpp_instance_classes=cfg['data']['scannetpp_instance_classes'])
    scene_dir = run_dir / 'scenes' / scene
    path = prepared_asset(root, scene, 'mesh.ply')
    signature = json.loads((scene_dir / 'scene_info.json').read_text())['context'].get('geometry', {})
    if signature.get('sha256') and signature['sha256'] != geometry_identity(path)['sha256']:
        raise ValueError(f'{scene}: archived and prepared mesh geometry differ')
    vertices = PlyData.read(str(path))['vertex']
    xyz = np.column_stack([vertices[k] for k in ('x', 'y', 'z')])
    p2l, num_leaves = read_partition(scene_dir / 'partition.npz')
    path = scene_dir / 'instance_predictions' / 'instances.npz'
    with np.load(path, allow_pickle=False) as inst:
        masks = read_region_masks(inst, path, p2l, num_leaves)
        labels = inst['labels']
        confidence = inst['scores']
        if peak_column:
            ranking, class_ids = inst['ranking_class_scores'], inst['class_ids']
    gt_ids = gt.instance_ids(vocabulary)
    if len(xyz) != len(gt_ids) or len(xyz) != masks.num_vertices:
        raise ValueError(f'{scene}: mesh, GT and prediction vertex counts differ')
    valid = gt.eval_mask if gt.eval_mask is not None else np.ones(len(gt_ids), bool)
    names = dict(zip(*get_vocabulary(vocabulary)))
    # Shared orthographic view with vertical z. A peak proposal may span the whole
    # room, so show it at its own scale to keep the other masks legible.
    xy = np.column_stack(((xyz[:, 0] - xyz[:, 1]) / np.sqrt(2),
                          (2 * xyz[:, 2] - xyz[:, 0] - xyz[:, 1]) / np.sqrt(6)))
    # Paper panels use a legend and scene heading in LaTeX.
    top, bottom = (.78, .93) if standalone else (.34, .53)
    figure = Figure(figsize=(13, 2.8 * len(ids) + top + bottom - .55))
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(ids), 5, squeeze=False)
    titles = ['Ground truth', 'Final-stage oracle', 'Full-pool oracle', 'GT-class score', 'Ranked Top-1 output']
    if peak_column:
        titles[2] = 'Peak score (rescaled)' if standalone else 'Peak score*'
    hit, extra, missed = '#00877b', '#d55e00', '#a4b0bd'
    for row_axes, gt_id in zip(axes, ids):
        obj = objects[gt_id]
        target = (gt_ids == gt_id) & valid
        # Keep sparse scans legible at print size, using one marker size per row.
        marker_size = np.clip(7000 / target.sum(), 1, 4)
        panels = [None, obj['final_oracle'], obj['by_score']['max_class'] if peak_column else obj['pool_oracle'],
                  obj['by_score']['ranking_class'], obj['by_score']['post_nms_top1']]
        visible_points = target.copy()
        shared_axes = []
        for i, (ax, panel) in enumerate(zip(row_axes, panels)):
            is_peak = peak_column and i == 2
            proposal = panel['row'] if panel is not None else None
            inside = target
            label = f"{names[obj['class_id']]} · GT {gt_id}"
            if panel is not None:
                inside = np.zeros(len(target), bool)
                label = 'No selected proposal\nIoU 0.000'
                if proposal is not None:
                    if not 0 <= proposal < len(masks):
                        raise ValueError(f'{scene}: report refers to absent row {proposal}')
                    begin, end = masks.indptr[proposal:proposal + 2]
                    inside = valid & np.isin(p2l, masks.leaves[begin:end])
                    iou = np.sum(target & inside) / np.sum(target | inside)
                    if not np.isclose(iou, panel['iou']):
                        raise ValueError(f'{scene}/{gt_id}: IoU of row {proposal} differs from report')
                    if i == 4 and (labels[proposal] != obj['class_id'] or
                                   not np.isclose(panel['score'], confidence[proposal])):
                        raise ValueError(f'{scene}/{gt_id}: archived Top-1 label or confidence differs from report')
                    selected_name = names.get(labels[proposal], 'unlabelled')
                    if is_peak:
                        # The class responsible for the peak can differ from the final output label.
                        col = ranking[proposal].argmax()
                        selected_name = names[class_ids[col]]
                        score, score_type = ranking[proposal, col], 'max'
                        if not np.isclose(score, panel['score']):
                            raise ValueError(f'{scene}/{gt_id}: archived peak score differs from report')
                    elif i == 4:
                        score, score_type = confidence[proposal], 'conf.'
                    else:
                        score = panel['score'] if i == 3 else panel['scores']['ranking_class']
                        score_type = '$S^{rk}$'
                    label = f'Row {proposal} · {selected_name}\nIoU {iou:.3f} · {score_type} {score:.3g}'
            if is_peak:
                _set_view([ax], xy[target | inside])
            else:
                shared_axes.append(ax)
                visible_points |= inside
            for selected, color in ((target & ~inside, missed), (inside & ~target, extra), (target & inside, hit)):
                points = xy[selected]
                ax.scatter(points[:, 0], points[:, 1], color=color, s=marker_size, linewidths=0, rasterized=True)
            if gt_id == ids[0]:
                ax.set_title(titles[i], fontsize=14)
            ax.set_xlabel(label, fontsize=12)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(False)
        _set_view(shared_axes, xy[visible_points])
    if standalone:
        legend = [Patch(color=c, label=k) for c, k in ((hit, 'Target / overlap'), (extra, 'Extra'), (missed, 'Missed'))]
        figure.suptitle(f'{scene}   ·   Extent selection', y=1 - .08 / figure.get_figheight(), fontsize=14)
        figure.legend(handles=legend, loc='lower center', ncol=3, frameon=False)
    figure.subplots_adjust(left=.01, right=.99, bottom=bottom / figure.get_figheight(),
                           top=1 - top / figure.get_figheight(), wspace=.08, hspace=.32)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--gt-id', type=int, nargs='+', required=True)
    parser.add_argument('--panel', action='store_true', help='Omit the scene title and legend for a composite figure')
    parser.add_argument('--peak-column', action='store_true',
                        help='Replace the full-pool oracle with the peak-score mask and its peak class at a separate scale')
    parser.add_argument('--out', type=Path, required=True, help='PDF or PNG output path')
    args = parser.parse_args()
    render(args.run_dir, args.scene, args.gt_id, args.out, standalone=not args.panel, peak_column=args.peak_column)
