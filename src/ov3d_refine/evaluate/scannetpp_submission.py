"""Convert saved ScanNet++ semantic predictions to dense benchmark labels."""
from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


def submission_labels(labels: np.ndarray, mesh_path: Path) -> np.ndarray:
    """Fill -1 from the nearest originally labelled vertex in metric XYZ.

    Equal-distance donors use the lowest original vertex index. An entirely
    abstaining scene receives class 0. No annotations or evaluation mask enter
    the fill, so the same rule applies to validation and unlabelled scenes.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.dtype.kind not in "iu" or not len(labels):
        raise ValueError("expected one integer semantic prediction per mesh vertex")
    if labels.min() < -1 or labels.max() >= 100:
        raise ValueError("ScanNet++ semantic predictions must be -1 or a class in 0..99")
    missing = np.flatnonzero(labels == -1)
    if not len(missing):
        return labels
    if len(missing) == len(labels):
        return np.zeros_like(labels)

    mesh = PlyData.read(mesh_path, mmap="r", known_list_len={"face": {"vertex_indices": 3}})
    vertex = mesh["vertex"].data
    if len(vertex) != len(labels):
        raise ValueError(f"{mesh_path}: mesh and prediction vertex counts differ")
    xyz = np.column_stack([vertex[axis] for axis in ("x", "y", "z")]).astype(np.float64, copy=False)
    donors = np.flatnonzero(labels >= 0)
    dense = labels.copy()
    if len(donors) == 1:
        dense[missing] = labels[donors[0]]
        return dense

    tree = cKDTree(xyz[donors])
    queries = xyz[missing]
    distances, indices = tree.query(queries, k=2)
    nearest = indices[:, 0].copy()
    for i in np.flatnonzero(distances[:, 0] == distances[:, 1]):
        radius = np.nextafter(distances[i, 0], np.inf)
        tied = np.asarray(tree.query_ball_point(queries[i], radius))
        delta = tree.data[tied] - queries[i]
        squared = np.einsum("ij,ij->i", delta, delta)
        nearest[i] = tied[squared == squared.min()].min()
    dense[missing] = labels[donors[nearest]]
    return dense
