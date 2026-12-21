"""Portable result bundles.

The NPZ contains dense uint8 masks in source-mesh vertex order. They are unpacked
in chunks while writing the ZIP member, so exporting a large scene never creates
the complete K-by-N dense matrix in memory. Instance views display a confidence-ranked prefix
of the submitted Top-1 predictions. The exported proposal masks keep their original order.
"""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement

from .artifact_colors import instance_palette, semantic_palette
from .artifact_instance_plot import render_instance_topdown
from .artifact_plot import save_topdown, topdown_figure, topdown_legend
from .data.labels import get_instance_classes, get_vocabulary
from .evaluate.instance import MIN_REGION_SIZE, ranked_prediction_rows

DATASETS = {"scannet20": "scannet20", "scannet200": "scannet200",
            "replica51": "replica", "scannetpp100": "scannetpp"}
_UNPACK_BYTES = 16 << 20
_GRAY = (128, 128, 128)
_SEM_UNLABELLED = (0, 0, 0)


@contextmanager
def _temporary(path: Path):
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_masks(path: Path, packed: np.ndarray, n: int, arrays: dict) -> np.ndarray:
    """Write all proposal masks to NPZ and return their vertex counts."""
    k = len(packed)
    sizes = np.zeros(k, np.int64)
    rows = max(1, _UNPACK_BYTES // max(1, n))
    with _temporary(path) as temporary, zipfile.ZipFile(
            temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
        with archive.open("masks.npy", "w", force_zip64=True) as member:
            np.lib.format.write_array_header_1_0(member, {
                "descr": np.lib.format.dtype_to_descr(np.dtype(np.uint8)),
                "fortran_order": False, "shape": (k, n)})
            for first in range(0, k, rows):
                dense = np.unpackbits(packed[first:first + rows], axis=1, count=n)
                if dense.nbytes:
                    member.write(memoryview(dense).cast("B"))
                sizes[first:first + len(dense)] = dense.sum(axis=1, dtype=np.int64)
        for key, value in arrays.items():
            with archive.open(key + ".npy", "w", force_zip64=True) as member:
                np.lib.format.write_array(member, np.asarray(value), allow_pickle=False)
    return sizes


def ranked_instance_view(packed: np.ndarray, n: int, labels: np.ndarray, scores: np.ndarray,
                         class_ids: np.ndarray, *, eval_mask: np.ndarray | None = None,
                         budget: int = 100, min_size: int = MIN_REGION_SIZE,
                         sizes: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return per-vertex proposal rows and the ordered prefix of eligible submitted masks.

    A shared vertex is coloured by its highest-ranked covering mask. Tied scores use
    original row order. If supplied, sizes must already count only evaluated vertices.
    """
    if packed.ndim != 2 or packed.dtype != np.uint8 or packed.shape[1] != (n + 7) // 8:
        raise ValueError("packed masks must be uint8 with shape (K, ceil(n / 8))")
    if not isinstance(budget, (int, np.integer)) or budget < 0:
        raise ValueError("instance visualization budget must be a nonnegative integer")
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask)
        if eval_mask.shape != (n,) or eval_mask.dtype != np.bool_:
            raise ValueError("eval_mask must contain one boolean per vertex")
    if sizes is None:
        sizes = np.empty(len(packed), np.int64)
        rows = max(1, _UNPACK_BYTES // max(1, n))
        for first in range(0, len(packed), rows):
            dense = np.unpackbits(packed[first:first + rows], axis=1, count=n)
            sizes[first:first + len(dense)] = dense.sum(
                axis=1, dtype=np.int64, where=True if eval_mask is None else eval_mask)
    if np.shape(sizes) != (len(packed),):
        raise ValueError("sizes must contain one evaluated vertex count per mask")
    order = ranked_prediction_rows(labels, scores, sizes, class_ids, min_size)[:budget]
    owner = np.full(n, -1, np.int32)
    for row in order[::-1]:
        owner[np.unpackbits(packed[row], count=n).view(bool)] = row
    if eval_mask is not None:
        owner[~eval_mask] = -1
    return owner, order


def _write_instance_view(output: Path, xyz: np.ndarray, faces: PlyElement | None,
                         owner: np.ndarray, order: np.ndarray, labels: np.ndarray, scores: np.ndarray,
                         vocabulary: str, *, scene_id: str, class_ids: np.ndarray, class_names: list[str],
                         min_size: int, eval_mask: np.ndarray | None, budget: int) -> dict:
    """Write the ranked proposal display and the source rows needed to reconstruct it."""
    count = len(labels)
    covered = owner >= 0
    visible_ids = np.unique(owner[covered])
    colors = np.full((len(xyz), 3), _GRAY, np.uint8)
    palette = instance_palette(count)
    colors[covered] = palette[owner[covered]]
    _write_ply(output / "vis_instances.ply", xyz, colors, faces)
    render_instance_topdown(
        output / "vis_topdown.png", xyz=xyz, colors=colors, owner=owner,
        labels=labels, class_names=class_names, palette=palette,
        method="Ours", dataset=DATASETS[vocabulary], scene_id=scene_id,
        label_source="Submitted Top-1", overlap_policy="highest_confidence_then_lowest_original_row")
    return {
        "instance_coverage": float(covered.mean()) if len(xyz) else 0.0,
        "visualization_instances": int(len(visible_ids)),
        "visualization_instance_ids": visible_ids.tolist(),
        "visualization_excluded_instance_ids": np.setdiff1d(np.arange(count), visible_ids).tolist(),
        "visualization_instance_source": "submitted_ranked_top1",
        "visualization_label_source": "submitted_top1_labels",
        "visualization_ranked_rows": order.tolist(),
        "visualization_ranked_labels": labels[order].tolist(),
        "visualization_ranked_scores": scores[order].tolist(),
        "visualization_budget": budget,
        "visualization_min_vertices": min_size,
        "visualization_evaluation_mask_applied": eval_mask is not None,
        "visualization_excluded_vertex_count": int((~eval_mask).sum()) if eval_mask is not None else 0,
        "visualization_class_ids": class_ids.tolist(), "visualization_class_names": class_names,
        "visualization_labels": labels[visible_ids].tolist(),
        "visualization_label_space": "instance_vocabulary_indices_aligned_with_visualization_instance_ids",
        "visualization_class_filter": "submitted_top1_label_in_instance_vocabulary",
        "visualization_overlap": "highest_confidence_then_lowest_original_row",
    }


def _mesh_faces(mesh: PlyData) -> PlyElement | None:
    if "face" not in mesh:
        return None
    face = mesh["face"]
    if "vertex_indices" not in face.data.dtype.names:
        raise ValueError("mesh faces must contain vertex_indices")
    polygons = face.data["vertex_indices"]
    lengths = np.fromiter((len(p) for p in polygons), np.int64, count=len(polygons))
    if np.any(lengths < 3):
        raise ValueError("mesh faces must have at least three vertices")
    if not len(lengths) or np.all(lengths == 3):
        return face
    # Replica contains quads; fan triangulation works in Open3D and preserves vertex order.
    triangles = []
    for length in np.unique(lengths):
        group = np.stack(polygons[lengths == length]).astype(np.int32)
        triangles.extend(group[:, [0, j, j + 1]] for j in range(1, int(length) - 1))
    values = np.concatenate(triangles)
    faces = np.empty(len(values), dtype=[("vertex_indices", "i4", (3,))])
    faces["vertex_indices"] = values
    return PlyElement.describe(faces, "face")


def _write_ply(path: Path, xyz: np.ndarray, colors: np.ndarray, faces: PlyElement | None) -> None:
    vertex = np.empty(len(xyz), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    for column, name in enumerate(("x", "y", "z")):
        vertex[name] = xyz[:, column]
    for column, name in enumerate(("red", "green", "blue")):
        vertex[name] = colors[:, column]
    elements = [PlyElement.describe(vertex, "vertex")]
    if faces is not None:
        elements.append(faces)
    with _temporary(path) as temporary:
        PlyData(elements, text=False, byte_order="<").write(str(temporary))


def _topdown(path: Path, xyz: np.ndarray, colors: np.ndarray, *,
             legend: list[tuple[str, tuple[int, ...]]] | None = None) -> None:
    """Export a title-free top-down plot and its separate, frameless legend.

    Use an explicit Agg canvas to avoid pyplot's process-global figure state in workers.
    """
    selected = np.empty(0, dtype=np.int64)
    if len(xyz):
        keep = xyz[:, 2] < np.percentile(xyz[:, 2], 99) - 0.4
        if not keep.any():
            keep[:] = True
        selected = np.flatnonzero(keep)
        selected = selected[::max(1, len(selected) // 300000)]
        selected = selected[np.argsort(xyz[selected, 2])]
    figure, _ = topdown_figure(xyz[selected], colors[selected])
    legend_figure = None
    try:
        if legend:
            legend_figure, _, _ = topdown_legend(
                [{"name": name, "colours": [np.asarray(color) / 255.0]}
                 for name, color in legend])
        with _temporary(path) as temporary:
            save_topdown(figure, temporary)
        if legend_figure is not None:
            legend_path = path.with_name(f"{path.stem}_legend.png")
            with _temporary(legend_path) as temporary:
                save_topdown(legend_figure, temporary)
    finally:
        figure.clear()
        if legend_figure is not None:
            legend_figure.clear()


def _write_semantic_view(output: Path, xyz: np.ndarray, faces: PlyElement | None,
                         vocabulary: str, custom_classes: list[str] | None,
                         sem_labels: np.ndarray, sem_observed: np.ndarray | None) -> dict:
    semantic_ids, semantic_names = get_vocabulary(vocabulary, custom_classes)
    n = len(xyz)
    colors = np.full((n, 3), _GRAY, np.uint8)
    semantic_colors = semantic_palette(vocabulary, custom_classes)
    sem_labelled = np.zeros(n, dtype=bool)
    semantic_counts = []
    for index, native_id in enumerate(semantic_ids):
        selected = sem_labels == native_id
        count = int(selected.sum())
        colors[selected] = semantic_colors[index]
        sem_labelled[selected] = True
        if count:
            semantic_counts.append((index, count))
    semantic_counts.sort(key=lambda item: (-item[1], item[0]))
    semantic_legend = [(semantic_names[index], tuple(int(c) for c in semantic_colors[index]))
                       for index, _ in semantic_counts]
    unknown = ~sem_labelled
    if sem_observed is None:
        unlabelled = unknown
        uncovered = np.zeros(n, dtype=bool)
    else:
        unlabelled = unknown & sem_observed
        uncovered = unknown & ~sem_observed
    colors[unlabelled] = _SEM_UNLABELLED
    if unlabelled.any():
        semantic_legend.append(("Unlabelled", _SEM_UNLABELLED))
    if not n or uncovered.any():
        semantic_legend.append(("Uncovered", _GRAY))
    _write_ply(output / "vis_semantic.ply", xyz, colors, faces)
    _topdown(output / "topdown_semantic.png", xyz, colors, legend=semantic_legend)
    return {
        "semantic_coverage": sum(count for _, count in semantic_counts) / n if n else 0.0,
        "semantic_hist_by_vertices": {semantic_names[index]: count for index, count in semantic_counts},
        "semantic_visualization": "independent_per_vertex_semantic_predictions",
    }


def export_scene_artifacts(out_dir: str | Path, *, scene_id: str, vocabulary: str,
                           mesh_path: str | Path, masks_packed: np.ndarray, num_vertices: int,
                           final_instance_count: int | None = None,
                           labels: np.ndarray, scores: np.ndarray, sem_labels: np.ndarray | None = None,
                           final_instance_owner: np.ndarray | None = None,
                           eval_mask: np.ndarray | None = None,
                           sem_observed: np.ndarray | None = None,
                           metadata: dict | None = None,
                           custom_classes: list[str] | None = None, scannetpp_instance_classes: int = 84) -> None:
    """Export all proposals and visualize the first 100 eligible ranked Top-1 predictions.

    ``labels`` and ``sem_labels`` use native dataset IDs, or zero-based query IDs
    with ``custom_classes``. Exported instance labels
    index ``class_names`` (the instance vocabulary), with -1 for abstentions or
    classes outside that vocabulary. Packed masks use NumPy's default big bit order.
    The source mesh's vertex order is kept; polygon faces are fan-triangulated.
    Optional per-vertex ``sem_observed`` distinguishes missing semantic classes:
    observed vertices are black (Unlabelled), unobserved vertices gray (Uncovered).
    Without observation flags, missing semantic classes are treated as Unlabelled.
    Overlaps in the display follow submitted confidence order. Uncovered and
    anonymized vertices are grey. ``final_instance_count`` is optional provenance
    for legacy callers and their ``final_instance_owner`` is ignored.
    """
    class_ids, class_names = get_instance_classes(vocabulary, custom_classes,
                                                  scannetpp_instance_classes=scannetpp_instance_classes)
    packed, labels, scores = (np.asarray(value) for value in (masks_packed, labels, scores))
    if not isinstance(num_vertices, (int, np.integer)) or isinstance(num_vertices, bool) or num_vertices < 0:
        raise ValueError("num_vertices must be a nonnegative integer")
    n = int(num_vertices)
    if packed.dtype != np.uint8 or packed.ndim != 2 or packed.shape[1] != (n + 7) // 8:
        raise ValueError("masks_packed must be uint8 with shape (K, ceil(num_vertices / 8))")
    k = len(packed)
    if final_instance_count is not None:
        final_count = np.asarray(final_instance_count)
        if final_count.shape != () or final_count.dtype.kind not in "iu" or not 0 <= int(final_count) <= k:
            raise ValueError("final_instance_count must be an integer between zero and the proposal count")
        final_instance_count = int(final_count)
    if eval_mask is not None:
        eval_mask = np.asarray(eval_mask)
        if eval_mask.shape != (n,) or eval_mask.dtype != np.bool_:
            raise ValueError("eval_mask must contain one boolean per vertex")
    if labels.shape != (k,) or labels.dtype.kind not in "iu" or np.any(labels < -1):
        raise ValueError("labels must have shape (K,) and contain integer native IDs or -1")
    if scores.shape != (k,) or scores.dtype.kind not in "fiu" or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("scores must have shape (K,) and contain finite nonnegative numbers")
    if sem_labels is not None:
        sem_labels = np.asarray(sem_labels)
        if sem_labels.shape != (n,) or sem_labels.dtype.kind not in "iu" or np.any(sem_labels < -1):
            raise ValueError("sem_labels must have shape (num_vertices,) and contain integer native IDs or -1")
    if sem_observed is not None:
        sem_observed = np.asarray(sem_observed)
        if sem_observed.shape != (n,) or sem_observed.dtype != np.bool_:
            raise ValueError("sem_observed must be bool with shape (num_vertices,)")
    mesh = PlyData.read(str(mesh_path))
    if "vertex" not in mesh or len(mesh["vertex"].data) != n:
        raise ValueError("prediction vertex count differs from source mesh")
    if not {"x", "y", "z"}.issubset(mesh["vertex"].data.dtype.names):
        raise ValueError("source mesh must contain x, y and z vertex coordinates")
    xyz = np.column_stack([mesh["vertex"].data[name] for name in ("x", "y", "z")]).astype(np.float32)
    if not np.isfinite(xyz).all():
        raise ValueError("source mesh coordinates must be finite")
    faces = _mesh_faces(mesh)
    indexed_labels = np.full(k, -1, np.int64)
    for index, native_id in enumerate(class_ids):
        indexed_labels[labels == native_id] = index
    metadata = metadata or {}
    # Validate metadata before producing any files.
    json.dumps(metadata, allow_nan=False)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = DATASETS[vocabulary]
    sizes = _write_masks(output / "pred_masks.npz", packed, n, {
        "scores": scores, "labels": indexed_labels, "class_names": np.asarray(class_names, dtype=str),
        "class_ids": class_ids, "native_labels": labels.astype(np.int64), "method": "ov3d",
        **({"vocabulary": "custom", "custom_classes": np.asarray(custom_classes, dtype=str)}
           if custom_classes is not None else {}),
        "dataset": dataset, "scene": scene_id})
    min_size = MIN_REGION_SIZE if custom_classes is None else 1
    budget = 100
    owner, order = ranked_instance_view(
        packed, n, labels, scores, class_ids, eval_mask=eval_mask, budget=budget, min_size=min_size,
        sizes=sizes if eval_mask is None else None)
    visualization = _write_instance_view(
        output, xyz, faces, owner, order, indexed_labels, scores, vocabulary, scene_id=scene_id,
        class_ids=class_ids, class_names=class_names, min_size=min_size, eval_mask=eval_mask, budget=budget)
    semantic = {}
    if sem_labels is not None:
        semantic = _write_semantic_view(output, xyz, faces, vocabulary, custom_classes, sem_labels, sem_observed)
    else:
        # A new instance-only export may replace an earlier all-output bundle.
        for name in ("vis_semantic.ply", "topdown_semantic.png", "topdown_semantic_legend.png"):
            (output / name).unlink(missing_ok=True)
    histogram = {}
    for index, name in enumerate(class_names):
        selected = indexed_labels == index
        if selected.any():
            histogram[name] = {"class_index": index, "class_id": int(class_ids[index]),
                               "masks": int(selected.sum()), "vertices": int(sizes[selected].sum())}
    summary = {
        "method": "ov3d", "dataset": dataset, "scene": scene_id,
        "output_task": "all" if sem_labels is not None else "instance-top1",
        "vocabulary": "custom" if custom_classes is not None else vocabulary,
        **({"custom_classes": custom_classes, "base_vocabulary": vocabulary} if custom_classes is not None else {}),
        "mesh_path": str(Path(mesh_path).resolve()), "vertex_order": "source_mesh",
        "triangulation": "fan_preserve_vertex_order", "K": k, "N": n,
        **({"final_instance_count": int(final_instance_count)} if final_instance_count is not None else {}),
        "num_classes": len(class_names), "num_labelled": int((indexed_labels >= 0).sum()),
        "mask_size_min": int(sizes.min()) if k else 0,
        "mask_size_median": float(np.median(sizes)) if k else 0.0,
        "mask_size_max": int(sizes.max()) if k else 0,
        "label_space": "zero_based_instance_vocabulary; -1=unlabelled",
        "class_ids": class_ids.tolist(), "class_names": class_names,
        "label_hist_by_vertices": histogram,
        **visualization,
        **semantic,
        "visualization_style": "baseline_matplotlib_300dpi",
        "metadata": metadata,
    }
    with _temporary(output / "summary.json") as temporary:
        temporary.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
