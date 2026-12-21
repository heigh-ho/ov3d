from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class CameraIntrinsics:
    K: np.ndarray
    width: int
    height: int


@dataclass
class FrameSet:
    scene_id: str
    frame_ids: np.ndarray
    poses: np.ndarray
    color_intrinsics: CameraIntrinsics
    depth_intrinsics: CameraIntrinsics
    color_paths: list[str]
    depth_paths: list[str]
    depth_shift: float = 1000.0
    num_frames_total: int = 0
    num_frames_valid_pose: int = 0
    max_candidate_frames: int | None = 0
    frame_stride: int | None = None


@dataclass
class PackedPredictions:
    """One frame's YOLOE output with bit-packed masks.

    ``masks_packed`` row ``m`` is ``np.packbits(mask_m.reshape(-1))`` (``ceil(height * width / 8)``
    bytes, most significant bit first), the layout stored by the prediction cache and consumed by the
    C++ core.
    """
    frame_id: int
    height: int
    width: int
    masks_packed: np.ndarray
    scores: np.ndarray
    class_scores: np.ndarray


@dataclass
class RunLedger:
    wall_time: float = 0.0
    stage_times: dict[str, float] = field(default_factory=dict)
    cache_state: str = "empty"
    model_calls: dict[str, int] = field(default_factory=dict)
    node_counts: dict[str, int] = field(default_factory=dict)
    failures: list[dict[str, Any]] = field(default_factory=list)
    # False: the pipeline's stage timers (Python and C++) are off and stage_times stays empty.
    stage_timing: bool = True

    def add_calls(self, name: str, n: int = 1) -> None:
        self.model_calls[name] = self.model_calls.get(name, 0) + int(n)
