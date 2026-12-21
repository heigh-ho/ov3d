"""Instance-colored top-down views and separately saved grouped legends."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

import numpy as np

from .artifact_plot import save_topdown, topdown_figure, topdown_legend


def _topmost_sample(xyz, indices, resolution=700):
    """Approximate top-view visibility to keep hidden instances out of legends."""
    if not len(indices):
        return indices
    xy = xyz[indices, :2]
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    cells = np.floor((xy - lo) / span.max() * (resolution - 1)).astype(np.int64)
    keys = cells[:, 1] * resolution + cells[:, 0]
    _, reverse_positions = np.unique(keys[::-1], return_index=True)
    return indices[len(indices) - 1 - reverse_positions]


def render_instance_topdown(path: str | Path, *, xyz: np.ndarray, colors: np.ndarray,
                            owner: np.ndarray, labels: np.ndarray, class_names: list[str],
                            palette: np.ndarray, method: str, dataset: str, scene_id: str,
                            label_source: str = "Predicted",
                            overlap_policy: str = "exporter supplied per-vertex ownership") -> dict:
    """Save instance colors and visible class/instance markers as separate PNGs.

    The legend is saved alongside ``path`` with a ``_legend`` filename suffix.
    Labels index ``class_names``; -1 is unlabelled. ``owner`` contains mask row
    indices or -1. Ownership and palette come from the exporter, so no mask or
    color inference changes the image. Tiny flat meshes keep all finite vertices
    when the usual ceiling cut would remove the complete mesh.
    """
    xyz, rgb, owner, labels, palette = (np.asarray(value) for value in
                                       (xyz, colors, owner, labels, palette))
    names = np.asarray(class_names, dtype=str)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape or rgb.dtype != np.uint8:
        raise ValueError("xyz and uint8 colors must have matching (N,3) shapes")
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or names.ndim != 1:
        raise ValueError("labels and class_names must be one-dimensional")
    if np.any(labels < -1) or np.any(labels >= len(names)):
        raise ValueError("instance labels must index class_names or be -1")
    if owner.shape != (len(xyz),) or owner.dtype.kind not in "iu":
        raise ValueError("owner must contain one integer mask index per mesh vertex")
    if np.any(owner < -1) or np.any(owner >= len(labels)):
        raise ValueError("owner must index labels or be -1")
    if palette.shape != (len(labels), 3) or palette.dtype != np.uint8:
        raise ValueError("palette must contain one uint8 RGB triplet per instance")
    expected = np.full(rgb.shape, 128, np.uint8)
    covered = owner >= 0
    expected[covered] = palette[owner[covered]]
    if not np.array_equal(expected, rgb):
        raise ValueError("vertex colors differ from the supplied ownership and instance palette")
    finite = np.isfinite(xyz).all(axis=1)
    if len(xyz) and not finite.any():
        raise ValueError("No finite mesh vertices")
    cutoff = float(np.percentile(xyz[finite, 2], 99.0) - 0.4) if len(xyz) else None
    keep = finite & (xyz[:, 2] < cutoff) if cutoff is not None else finite.copy()
    if not keep.any():
        keep = finite.copy()
    category = np.full(len(xyz), -1, np.int64)
    category[covered] = labels[owner[covered]]
    ceiling_classes = np.flatnonzero(np.char.lower(names) == "ceiling")
    if len(ceiling_classes):
        keep &= ~np.isin(category, ceiling_classes)
    indices = np.flatnonzero(keep)
    if len(indices) > 300000:
        indices = np.random.RandomState(0).choice(indices, size=300000, replace=False)
    indices = indices[np.argsort(xyz[indices, 2], kind="stable")]
    visible = _topmost_sample(xyz, indices)
    visible_ids = np.unique(owner[visible])
    visible_ids = visible_ids[visible_ids >= 0]
    visible_labels = np.unique(labels[visible_ids])
    legend_labels = sorted((int(label) for label in visible_labels if label >= 0),
                           key=lambda label: str(names[label]).lower())
    if -1 in visible_labels:
        legend_labels.append(-1)
    groups, classes, class_instance_colors, instance_colors = [], {}, {}, {}
    for label in legend_labels:
        ids = visible_ids[labels[visible_ids] == label]
        name = str(names[label]) if label >= 0 else "Unlabelled"
        entries = [{"instance_id": int(k), "rgb": palette[k].astype(int).tolist()} for k in ids]
        classes[name] = len(ids)
        class_instance_colors[name] = entries
        instance_colors.update({str(entry["instance_id"]): entry["rgb"] for entry in entries})
        groups.append({"name": name, "colours": [palette[k] / 255.0 for k in ids]})
    if not len(xyz) or np.any(owner[visible] < 0):
        groups.append({"name": "Uncovered", "colours": [np.full(3, 128 / 255.0)]})
    display_method = {"gt": "GT", "ov3d": "OV3D"}.get(method.lower(), method)
    figure, _ = topdown_figure(xyz[indices], rgb[indices])
    legend_figure, groups, legend_columns = topdown_legend(groups, instance_chips=True)
    description = {
        "method": method, "dataset": dataset, "scene": scene_id,
        "semantic_source": f"{label_source} instance labels supplied by exporter",
        "classes": classes, "color_source": "vis_instances.ply",
        "instance_colors": instance_colors, "class_instance_colors": class_instance_colors,
        "groups": [{"name": group["name"],
                    "colors": [np.round(np.asarray(color) * 255).astype(int).tolist()
                               for color in group["colours"]]} for group in groups],
        "vertex_colors_verified": True, "legend_columns": legend_columns,
        "annotation_names": [], "annotation_count": 0, "points": len(indices),
        "ceiling_percentile": 99.0, "ceiling_clearance_m": 0.4, "ceiling_cutoff_m": cutoff,
        "overlap_policy": overlap_policy,
    }
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    legend_output = output.with_name(f"{output.stem}_legend.png")
    metadata = {"Title": f"{display_method} {dataset}/{scene_id}: instance predictions",
                "Description": json.dumps(description, ensure_ascii=True)}
    try:
        for rendered, target in ((figure, output), (legend_figure, legend_output)):
            descriptor, filename = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
            os.close(descriptor)
            temporary = Path(filename)
            try:
                save_topdown(rendered, temporary, metadata=metadata)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    finally:
        figure.clear()
        legend_figure.clear()
    return description
