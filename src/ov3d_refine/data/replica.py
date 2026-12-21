"""Read the published eight-scene Replica RGB-D / mesh evaluation bundle."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import FRAME_BUDGET
from .prepared import link_scene_assets
from .scannet import FRAME_IDS_FILE, META_FILE, POSES_FILE, color_relpath, depth_relpath

DEPTH_SHIFT = 6553.5
SCENE_IDS = tuple(f"office{i}" for i in range(5)) + tuple(f"room{i}" for i in range(3))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class ReplicaIndex:
    source_root: Path
    scene_id: str
    mesh_path: Path
    frame_ids: np.ndarray
    poses: np.ndarray
    pose_valid: np.ndarray
    intrinsics: np.ndarray
    width: int
    height: int
    source_manifest_sha256: str


def _frame_files(directory: Path, suffix: str) -> dict[int, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    result = {}
    for path in directory.iterdir():
        if path.suffix != suffix or not path.is_file():
            continue
        if not path.stem.isdigit() or str(int(path.stem)) != path.stem:
            raise ValueError(f"{path}: expected a canonical nonnegative frame id")
        result[int(path.stem)] = path
    if not result:
        raise ValueError(f"{directory}: no {suffix} frames")
    return result


def index_scene(scene_id: str, raw_root: str | Path) -> ReplicaIndex:
    if scene_id not in SCENE_IDS:
        raise ValueError(f"unknown Replica scene {scene_id!r}; expected one of {SCENE_IDS}")
    root = Path(raw_root).resolve()
    scene = root / scene_id
    mesh = scene / f"{scene_id}_mesh.ply"
    if not mesh.is_file():
        raise FileNotFoundError(f"published Replica bundle mesh missing: {mesh}")
    color = _frame_files(scene / "color", ".jpg")
    depth = _frame_files(scene / "depth", ".png")
    pose = _frame_files(scene / "poses", ".txt")
    if color.keys() != depth.keys() or color.keys() != pose.keys():
        raise ValueError(f"{scene}: RGB, depth and pose frame ids must match exactly")
    ids = np.asarray(sorted(color), dtype=np.int64)
    intrinsic_path = scene / "intrinsics.txt"
    matrix = np.loadtxt(intrinsic_path, dtype=np.float64)
    if matrix.shape not in ((3, 3), (4, 4)):
        raise ValueError(f"{intrinsic_path}: expected a 3x3 or 4x4 matrix")
    K = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])):
        raise ValueError(f"{intrinsic_path}: invalid pinhole intrinsics")
    with Image.open(color[int(ids[0])]) as image:
        width, height = image.size
    first_depth = cv2.imread(str(depth[int(ids[0])]), cv2.IMREAD_UNCHANGED)
    if first_depth is None or first_depth.dtype != np.uint16 or first_depth.shape != (height, width):
        raise ValueError(f"{scene}: expected aligned RGB and uint16 depth images")
    poses = []
    valid = []
    digest = hashlib.sha256()
    digest.update(matrix.tobytes())
    for fid in ids:
        camera = np.loadtxt(pose[int(fid)], dtype=np.float64)
        if camera.shape != (4, 4):
            raise ValueError(f"{pose[int(fid)]}: expected a 4x4 camera-to-world matrix")
        finite = bool(np.isfinite(camera).all())
        if finite and (not np.allclose(camera[3], [0, 0, 0, 1], atol=1e-5)
                       or not np.allclose(camera[:3, :3].T @ camera[:3, :3], np.eye(3), atol=1e-3)
                       or not np.isclose(np.linalg.det(camera[:3, :3]), 1, atol=1e-3)):
            raise ValueError(f"{pose[int(fid)]}: invalid rigid camera-to-world matrix")
        poses.append(camera)
        valid.append(finite)
        digest.update(camera.tobytes())
        for path in (color[int(fid)], depth[int(fid)], pose[int(fid)]):
            file_stat = path.stat()
            digest.update(f"{path.relative_to(root)}:{file_stat.st_size}:{file_stat.st_mtime_ns}\n".encode())
    if not any(valid):
        raise ValueError(f"{scene}: no finite camera poses")
    return ReplicaIndex(root, scene_id, mesh, ids, np.asarray(poses), np.asarray(valid, bool),
                        K, width, height, digest.hexdigest())


def prepare_scene(scene_id: str, raw_root: str | Path, out_root: str | Path,
                  overwrite: bool = False, *, max_candidate_frames: int | None = FRAME_BUDGET,
                  frame_stride: int | None = None) -> dict:
    # Import here to share the exact ScanNet candidate rule without a module cycle.
    from .prepare import FORMAT_VERSION, is_prepared, sampling_metadata, select_candidates

    started = time.perf_counter()
    index = index_scene(scene_id, raw_root)
    mesh_sha = sha256_file(index.mesh_path)
    identity = {"dataset": "replica", "source_root": str(index.source_root),
                "mesh_path": str(index.mesh_path), "mesh_sha256": mesh_sha,
                "source_manifest_sha256": index.source_manifest_sha256}
    final = Path(out_root) / scene_id
    source_scene = index.source_root / scene_id
    if final.resolve() == source_scene or source_scene in final.resolve().parents:
        raise ValueError(f"{final}: prepared output must be outside the source scene directory")
    sampling = sampling_metadata(max_candidate_frames, frame_stride)
    if not overwrite and is_prepared(final):
        meta = json.loads((final / META_FILE).read_text())
        if (any(meta.get(key) != value for key, value in (identity | sampling).items())
                or meta.get("depth_shift") != DEPTH_SHIFT):
            raise ValueError(f"{final}: prepared Replica source or geometry changed; use --overwrite")
        meta.update(link_scene_assets(scene_id, raw_root, final, "replica51"))
        (final / META_FILE).write_text(json.dumps(meta, indent=1))
        return {"status": "skipped", **meta}
    candidate_ids = select_candidates(index.frame_ids[index.pose_valid], max_candidate_frames, frame_stride)
    candidate_indices = np.searchsorted(index.frame_ids, candidate_ids)
    index_time = time.perf_counter() - started
    tmp = final.parent / f".{scene_id}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        (tmp / "color").mkdir(parents=True)
        (tmp / "depth").mkdir()
        assets = link_scene_assets(scene_id, raw_root, tmp, "replica51")
        written = empty = 0
        for fid in candidate_ids:
            color_source = source_scene / color_relpath(fid)
            depth_source = source_scene / depth_relpath(fid)
            with Image.open(color_source) as image:
                if image.format != "JPEG" or image.size != (index.width, index.height):
                    raise ValueError(f"{color_source}: expected matching-resolution JPEG")
            depth = cv2.imread(str(depth_source), cv2.IMREAD_UNCHANGED)
            if depth is None or depth.dtype != np.uint16 or depth.shape != (index.height, index.width):
                raise ValueError(f"{depth_source}: expected matching-resolution uint16 depth")
            empty += int(not depth.any())
            for source, target in ((color_source, tmp / color_relpath(fid)),
                                   (depth_source, tmp / depth_relpath(fid))):
                shutil.copyfile(source, target)
                written += target.stat().st_size
        np.save(tmp / FRAME_IDS_FILE, candidate_ids)
        np.save(tmp / POSES_FILE, index.poses[candidate_indices])
        written += (tmp / FRAME_IDS_FILE).stat().st_size + (tmp / POSES_FILE).stat().st_size
        intrinsic = {"K": index.intrinsics.tolist(), "width": index.width, "height": index.height}
        meta = {"format_version": FORMAT_VERSION, "scene_id": scene_id, **identity, **assets,
                "sensor_name": "Replica published RGB-D", "depth_shift": DEPTH_SHIFT,
                "color_intrinsics": intrinsic, "depth_intrinsics": intrinsic,
                "color_extrinsic": np.eye(4).tolist(), "depth_extrinsic": np.eye(4).tolist(),
                "pose_convention": "camera_to_world_opencv", "num_frames_total": len(index.frame_ids),
                "num_frames_valid_pose": int(index.pose_valid.sum()), **sampling, "num_candidates": len(candidate_ids),
                "num_candidates_empty_depth": empty, "frame_ids": candidate_ids.tolist(),
                "bytes_written": written, "index_time_s": index_time,
                "prep_wall_time_s": time.perf_counter() - started}
        (tmp / META_FILE).write_text(json.dumps(meta, indent=1))
        if final.exists():
            shutil.rmtree(final)
        tmp.rename(final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"status": "prepared", **meta}
