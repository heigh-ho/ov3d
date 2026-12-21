"""Prediction archive markers and readers shared by inference and evaluation."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import INFERENCE_TASKS

GLOBAL_HYPOTHESIS_LIMIT = 600
# instances.npz stores spatial mask r as the partition leaves region_leaves[region_indptr[r]:region_indptr[r + 1]]
# in ascending order with no duplicates. partition.npz maps the vertices to leaves.
MASK_FORMAT = "region_leaves"


def require_final_top1_scores(run_dir: Path) -> None:
    """A transductive run publishes final scores only after fitting its entire scene split."""
    status_path = run_dir / "status.json"
    if status_path.is_file() and json.loads(status_path.read_text()).get("top1_calibration", "complete") != "complete":
        raise ValueError(f"{run_dir}: transductive Top-1 calibration is incomplete")


def read_output_task(prediction, path: str | Path) -> str:
    """Read the required scalar task marker from a prediction archive."""
    if "output_task" not in prediction:
        raise ValueError(f"{path}: missing required output_task")
    task = np.asarray(prediction["output_task"])
    if task.shape != () or task.dtype.kind != "U" or task.item() not in INFERENCE_TASKS:
        raise ValueError(f"{path}: output_task must be a scalar string in {INFERENCE_TASKS}")
    return task.item()


@dataclass(frozen=True)
class RegionMasks:
    """Spatial masks as unions of partition leaves: mask r covers the vertices v whose leaf ``point_to_leaf[v]``
    is one of ``leaves[indptr[r]:indptr[r + 1]]`` (ascending and unique)."""
    indptr: np.ndarray  # int64 [num_masks + 1]
    leaves: np.ndarray  # int32 [indptr[-1]]
    point_to_leaf: np.ndarray  # [num_vertices]
    num_leaves: int

    def __len__(self) -> int:
        return len(self.indptr) - 1

    @property
    def num_vertices(self) -> int:
        return len(self.point_to_leaf)

    def packed(self) -> np.ndarray:
        """The masks bit-packed over the vertices, ``np.packbits(dense masks, axis=1)`` (built by the C++ core)."""
        from . import _core

        return _core.scene.pack_region_masks(self.indptr, self.leaves, self.point_to_leaf, self.num_leaves)


def read_partition(path: str | Path) -> tuple[np.ndarray, int]:
    """(point_to_leaf, num_leaves) of a partition.npz archive."""
    with np.load(path, allow_pickle=False) as part:
        num_leaves = np.asarray(part["num_leaves"])
        if num_leaves.shape != () or num_leaves.dtype.kind not in "iu" or int(num_leaves) < 0:
            raise ValueError(f"{path}: num_leaves must be a nonnegative integer scalar")
        point_to_leaf = part["point_to_leaf"]
    if point_to_leaf.ndim != 1 or point_to_leaf.dtype.kind not in "iu" or \
            (point_to_leaf.size and not 0 <= point_to_leaf.min() <= point_to_leaf.max() < int(num_leaves)):
        raise ValueError(f"{path}: point_to_leaf must be an integer vector in [0, num_leaves)")
    return point_to_leaf, int(num_leaves)


def read_region_masks(inst, path: str | Path, point_to_leaf: np.ndarray, num_leaves: int) -> RegionMasks:
    """The spatial masks of an open instances.npz archive ``inst`` over its scene's partition."""
    if "mask_format" not in inst:
        raise ValueError(f"{path}: missing required mask_format")
    mask_format = np.asarray(inst["mask_format"])
    if mask_format.shape != () or mask_format.dtype.kind != "U" or mask_format.item() != MASK_FORMAT:
        raise ValueError(f"{path}: unknown mask_format (expected {MASK_FORMAT!r})")
    num_vertices = np.asarray(inst["num_vertices"])
    if num_vertices.shape != () or num_vertices.dtype.kind not in "iu" or int(num_vertices) != len(point_to_leaf):
        raise ValueError(f"{path}: vertex count does not match the partition")
    indptr, leaves = inst["region_indptr"], inst["region_leaves"]
    if indptr.ndim != 1 or indptr.dtype.kind not in "iu" or leaves.ndim != 1 or leaves.dtype.kind not in "iu":
        raise ValueError(f"{path}: region_indptr and region_leaves must be integer vectors")
    if not len(indptr) or indptr[0] != 0 or np.any(indptr[1:] < indptr[:-1]) or indptr[-1] != len(leaves):
        raise ValueError(f"{path}: region_indptr must be nondecreasing from 0 to len(region_leaves)")
    if leaves.size and not 0 <= leaves.min() <= leaves.max() < num_leaves:
        raise ValueError(f"{path}: region_leaves must lie in [0, num_leaves)")
    indptr, leaves = indptr.astype(np.int64, copy=False), leaves.astype(np.int32, copy=False)
    # A mask's vertex counts are the sums of its leaves' counts only if no leaf repeats in it.
    continues = np.ones(len(leaves), bool)  # leaves[j] belongs to the mask of leaves[j - 1]
    continues[indptr[:-1][indptr[:-1] < len(leaves)]] = False
    if not np.all(np.diff(leaves)[continues[1:]] > 0):
        raise ValueError(f"{path}: the leaves of each region must be ascending and unique")
    return RegionMasks(indptr, leaves, point_to_leaf, num_leaves)
