from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..types import CameraIntrinsics, FrameSet

META_FILE = "meta.json"
POSES_FILE = "poses.npy"
FRAME_IDS_FILE = "frame_ids.npy"


@lru_cache(maxsize=32)
def _geometry_identity(path: str, size: int, mtime_ns: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    num_vertices = None
    with open(path, "rb") as stream:
        if stream.readline().strip() != b"ply":
            raise ValueError(f"{path}: expected a PLY mesh")
        stream.seek(0)
        for line in stream:
            digest.update(line)
            if line.startswith(b"element vertex "):
                num_vertices = int(line.split()[2])
            if line.strip() == b"end_header":
                break
        else:
            raise ValueError(f"{path}: missing PLY end_header")
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    if num_vertices is None or num_vertices < 1:
        raise ValueError(f"{path}: missing or empty vertex element")
    return digest.hexdigest(), num_vertices


def geometry_identity(mesh_path: str | Path) -> dict:
    """Identify the exact mesh bytes, including its vertex and face order."""
    path = Path(mesh_path).resolve()
    stat = path.stat()
    digest, n = _geometry_identity(str(path), stat.st_size, stat.st_mtime_ns)
    return {"sha256": digest, "num_vertices": n}


def color_relpath(fid: int) -> str:
    return f"color/{int(fid)}.jpg"


def depth_relpath(fid: int) -> str:
    return f"depth/{int(fid)}.png"


def scene_dir(raw_root: str | Path, scene_id: str) -> Path:
    root = Path(raw_root)
    for d in (root / "scans" / scene_id, root / scene_id):
        if d.is_dir():
            return d
    raise FileNotFoundError(f"no scan directory for {scene_id} under {root}")


def resolve_mesh_path(scene_id: str, raw_root: str | Path, mesh_suffix: str = "_vh_clean_2.ply",
                      *, vocabulary: str | None = None) -> Path:
    if vocabulary == "scannetpp100":
        from .scannetpp import mesh_path

        return mesh_path(raw_root, scene_id)
    return scene_dir(raw_root, scene_id) / f"{scene_id}{mesh_suffix}"


def _intrinsics(d: dict) -> CameraIntrinsics:
    return CameraIntrinsics(K=np.asarray(d["K"], dtype=np.float64), width=int(d["width"]), height=int(d["height"]))


def load_frameset(scene_id: str, prepared_root: str | Path) -> FrameSet:
    d = Path(prepared_root) / scene_id
    meta = json.loads((d / META_FILE).read_text())
    frame_ids = np.load(d / FRAME_IDS_FILE).astype(np.int64)
    poses = np.load(d / POSES_FILE).astype(np.float64)
    n = int(meta["num_candidates"])
    if frame_ids.shape != (n,) or poses.shape != (n, 4, 4):
        raise ValueError(f"{d}: frame_ids {frame_ids.shape} / poses {poses.shape} inconsistent with {n} candidates")
    if n > 1 and not (np.diff(frame_ids) > 0).all():
        raise ValueError(f"{d}: frame ids are not strictly increasing")
    if not np.isfinite(poses).all():
        raise ValueError(f"{d}: non-finite candidate pose")
    root = str(d)  # joined as strings: joining Paths took 0.7 ms (64 frames), before a scene can read its first frame
    return FrameSet(
        scene_id=scene_id,
        frame_ids=frame_ids,
        poses=poses,
        color_intrinsics=_intrinsics(meta["color_intrinsics"]),
        depth_intrinsics=_intrinsics(meta["depth_intrinsics"]),
        color_paths=[f"{root}/{color_relpath(f)}" for f in frame_ids],
        depth_paths=[f"{root}/{depth_relpath(f)}" for f in frame_ids],
        depth_shift=float(meta["depth_shift"]),
        num_frames_total=int(meta["num_frames_total"]),
        num_frames_valid_pose=int(meta["num_frames_valid_pose"]),
        max_candidate_frames=meta["max_candidate_frames"],
        frame_stride=meta.get("frame_stride"),
    )
