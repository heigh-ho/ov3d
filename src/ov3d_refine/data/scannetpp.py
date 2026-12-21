"""Prepare aligned ScanNet++ v2 iPhone RGB-D without expanding full videos."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import time
import zlib
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import FRAME_BUDGET
from .prepared import link_scene_assets
from .scannet import FRAME_IDS_FILE, META_FILE, POSES_FILE, color_relpath, depth_relpath

DEPTH_WIDTH, DEPTH_HEIGHT = 256, 192
DEPTH_SHIFT = 1000.0
ADAPTER_VERSION = 1
_FRAME_NAME = re.compile(r"frame_(\d+)\.[^.]+$", re.IGNORECASE)
_CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 4: ("OPENCV", 8)}


def scene_path(raw_root: str | Path, scene_id: str) -> Path:
    root = Path(raw_root)
    for candidate in (root / "data" / scene_id, root / scene_id):
        if (candidate / "scans").is_dir():
            return candidate
    raise FileNotFoundError(f"no ScanNet++ scene {scene_id!r} under {root}")


def mesh_path(raw_root: str | Path, scene_id: str) -> Path:
    return scene_path(raw_root, scene_id) / "scans" / "mesh_aligned_0.05.ply"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Camera:
    camera_id: int
    width: int
    height: int
    K: np.ndarray
    distortion: np.ndarray
    model: str


def _camera(camera_id: int, model: str, width: int, height: int, params) -> Camera:
    params = np.asarray(params, np.float64)
    counts = {"SIMPLE_PINHOLE": 3, "PINHOLE": 4, "OPENCV": 8}
    if model not in counts or params.shape != (counts[model],):
        raise ValueError(f"camera {camera_id}: unsupported model/parameters {model}")
    if width < 1 or height < 1 or not np.isfinite(params).all():
        raise ValueError(f"camera {camera_id}: invalid dimensions or calibration")
    if model == "SIMPLE_PINHOLE":
        fx, cx, cy = params
        fy = fx
    else:
        fx, fy, cx, cy = params[:4]
    if fx <= 0 or fy <= 0:
        raise ValueError(f"camera {camera_id}: nonpositive focal length")
    # COLMAP uses pixel corners; OpenCV arrays and our projector use centers.
    K = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1]], np.float64)
    distortion = params[4:].copy() if model == "OPENCV" else np.zeros(4, np.float64)
    return Camera(camera_id, width, height, K, distortion, model)


def _read_exact(stream, count: int) -> bytes:
    data = stream.read(count)
    if len(data) != count:
        raise ValueError(f"{getattr(stream, 'name', 'input')}: truncated binary data")
    return data


def read_cameras(path: Path) -> dict[int, Camera]:
    cameras = {}
    if path.suffix == ".txt":
        for line in path.read_text().splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            values = line.split()
            if len(values) < 7:
                raise ValueError(f"{path}: malformed camera record")
            cid, model, width, height = int(values[0]), values[1], int(values[2]), int(values[3])
            if cid in cameras:
                raise ValueError(f"{path}: duplicate camera ID {cid}")
            cameras[cid] = _camera(cid, model, width, height, list(map(float, values[4:])))
    else:
        with path.open("rb") as stream:
            count, = struct.unpack("<Q", _read_exact(stream, 8))
            for _ in range(count):
                cid, model_id, width, height = struct.unpack("<iiQQ", _read_exact(stream, 24))
                if model_id not in _CAMERA_MODELS:
                    raise ValueError(f"{path}: unsupported COLMAP model ID {model_id}")
                model, num_params = _CAMERA_MODELS[model_id]
                params = struct.unpack("<" + "d" * num_params, _read_exact(stream, 8 * num_params))
                if cid in cameras:
                    raise ValueError(f"{path}: duplicate camera ID {cid}")
                cameras[cid] = _camera(cid, model, width, height, params)
    if not cameras:
        raise ValueError(f"{path}: no cameras")
    return cameras


def _pose(qvec, tvec) -> np.ndarray | None:
    q = np.asarray(qvec, np.float64)
    t = np.asarray(tvec, np.float64)
    if not np.isfinite(q).all() or not np.isfinite(t).all():
        return None
    length = np.linalg.norm(q)
    if not np.isclose(length, 1, atol=1e-3):
        return None
    w, x, y, z = q / length
    R = np.array([[1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
                  [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
                  [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)]])
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t
    return c2w


def read_images(path: Path) -> list[dict]:
    records = []
    if path.suffix == ".txt":
        with path.open() as stream:
            while line := stream.readline():
                if not line.strip() or line.lstrip().startswith("#"):
                    continue
                values = line.split(maxsplit=9)
                if len(values) != 10:
                    raise ValueError(f"{path}: malformed image record")
                records.append((int(values[0]), list(map(float, values[1:5])),
                                list(map(float, values[5:8])), int(values[8]), values[9].strip()))
                # COLMAP has a second (possibly empty) line of 2D observations.
                stream.readline()
    else:
        with path.open("rb") as stream:
            count, = struct.unpack("<Q", _read_exact(stream, 8))
            for _ in range(count):
                values = struct.unpack("<idddddddi", _read_exact(stream, 64))
                name = bytearray()
                while (char := _read_exact(stream, 1)) != b"\0":
                    name.extend(char)
                    if len(name) > 4096:
                        raise ValueError(f"{path}: image name too long")
                records.append((values[0], values[1:5], values[5:8], values[8], name.decode()))
                observations, = struct.unpack("<Q", _read_exact(stream, 8))
                if observations * 24 > path.stat().st_size - stream.tell():
                    raise ValueError(f"{path}: truncated point observations")
                stream.seek(observations * 24, 1)
    images, seen = [], set()
    for image_id, qvec, tvec, camera_id, name in records:
        match = _FRAME_NAME.fullmatch(Path(name).name)
        if match is None:
            raise ValueError(f"{path}: expected frame_<id> image name, got {name!r}")
        fid = int(match.group(1))
        if fid in seen:
            raise ValueError(f"{path}: duplicate frame ID {fid}")
        seen.add(fid)
        images.append({"frame_id": fid, "image_id": image_id, "camera_id": camera_id,
                       "name": name, "pose": _pose(qvec, tvec)})
    return sorted(images, key=lambda image: image["frame_id"])


def _meters_to_mm(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, np.float32)
    valid = np.isfinite(depth) & (depth > 0) & (depth < 65.535)
    return (np.where(valid, depth, 0) * np.float32(1000)).astype(np.uint16)


def _decode_depth_block(data: bytes) -> np.ndarray:
    pixels = DEPTH_WIDTH * DEPTH_HEIGHT
    try:
        raw = zlib.decompress(data, wbits=-zlib.MAX_WBITS)
        if len(raw) == pixels * 4:
            return _meters_to_mm(np.frombuffer(raw, "<f4").reshape(DEPTH_HEIGHT, DEPTH_WIDTH))
    except zlib.error:
        pass
    try:
        import lz4.block
    except ImportError as exc:
        raise ImportError("LZ4-compressed iPhone depth requires the 'lz4' package") from exc
    try:
        raw = lz4.block.decompress(data, uncompressed_size=pixels * 2)
    except Exception as exc:
        raise ValueError("invalid per-frame LZ4/deflate depth block") from exc
    if len(raw) != pixels * 2:
        raise ValueError("invalid decompressed depth frame size")
    return np.frombuffer(raw, "<u2").reshape(DEPTH_HEIGHT, DEPTH_WIDTH).copy()


def read_selected_depth(path: Path, wanted_ids) -> tuple[dict[int, np.ndarray], int, str]:
    """Decode sequentially, retaining at most the requested uint16 frames."""
    wanted = set(map(int, wanted_ids))
    if not wanted or min(wanted) < 0:
        raise ValueError("depth frame IDs must be a nonempty nonnegative set")
    selected = {}
    size = path.stat().st_size
    per_frame = False
    with path.open("rb") as stream:
        prefix = stream.read(4)
        if len(prefix) == 4:
            block_size, = struct.unpack("<I", prefix)
            if 0 < block_size <= min(size - 4, 1 << 20):
                try:
                    _decode_depth_block(_read_exact(stream, block_size))
                    per_frame = True
                except (ValueError, ImportError):
                    pass
    if per_frame:
        count = 0
        with path.open("rb") as stream:
            while prefix := stream.read(4):
                if len(prefix) != 4:
                    raise ValueError(f"{path}: truncated depth block length")
                block_size, = struct.unpack("<I", prefix)
                if not 0 < block_size <= min(size - stream.tell(), 1 << 20):
                    raise ValueError(f"{path}: invalid depth block length at frame {count}")
                if count in wanted:
                    selected[count] = _decode_depth_block(_read_exact(stream, block_size))
                else:
                    stream.seek(block_size, 1)
                count += 1
        codec = "per_frame_lz4_uint16_or_deflate_float32"
    else:
        frame_bytes = DEPTH_WIDTH * DEPTH_HEIGHT * 4
        decompressor = zlib.decompressobj(wbits=-zlib.MAX_WBITS)
        pending = bytearray()
        count = 0

        def consume(data):
            nonlocal count
            pending.extend(data)
            complete = len(pending) // frame_bytes
            for offset in range(complete):
                if count in wanted:
                    raw = pending[offset * frame_bytes:(offset + 1) * frame_bytes]
                    selected[count] = _meters_to_mm(np.frombuffer(raw, "<f4").reshape(DEPTH_HEIGHT, DEPTH_WIDTH))
                count += 1
            if complete:
                del pending[:complete * frame_bytes]

        try:
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    while block:
                        consume(decompressor.decompress(block, 1 << 20))
                        block = decompressor.unconsumed_tail
            consume(decompressor.flush())
        except zlib.error as exc:
            raise ValueError(f"{path}: invalid global deflate depth (or missing LZ4 support)") from exc
        if not decompressor.eof or decompressor.unused_data or pending:
            raise ValueError(f"{path}: truncated or misaligned global depth stream")
        codec = "global_deflate_float32"
    missing = wanted - selected.keys()
    if missing:
        raise ValueError(f"{path}: missing selected depth frames {sorted(missing)}; total={count}")
    return selected, count, codec


def _selected_video_frames(path: Path, wanted_ids):
    ids = list(map(int, wanted_ids))
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not capture.isOpened():
        capture.release()
        raise OSError(f"cannot open iPhone video {path}")
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        selected_index = 0
        for fid in range(ids[-1] + 1):
            if not capture.grab():
                raise ValueError(f"{path}: missing selected frame {ids[selected_index]} (video ended at {fid})")
            if fid != ids[selected_index]:
                continue
            ok, frame = capture.retrieve()
            if not ok or frame is None:
                raise OSError(f"{path}: cannot decode selected frame {fid}")
            yield fid, frame
            selected_index += 1
            if selected_index == len(ids):
                break
    finally:
        capture.release()


def _scaled_K(K: np.ndarray, source_size: tuple[int, int], target_size: tuple[int, int]) -> np.ndarray:
    sx, sy = target_size[0] / source_size[0], target_size[1] / source_size[1]
    result = K.copy()
    result[0] *= sx
    result[1] *= sy
    result[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    result[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return result


def rectification_maps(source: Camera, target: Camera):
    source_size, target_size = (source.width, source.height), (target.width, target.height)
    depth_size = (DEPTH_WIDTH, DEPTH_HEIGHT)
    color_maps = cv2.initUndistortRectifyMap(source.K, source.distortion, np.eye(3),
                                           target.K, target_size, cv2.CV_32FC1)
    depth_maps = cv2.initUndistortRectifyMap(_scaled_K(source.K, source_size, depth_size),
                                           source.distortion, np.eye(3),
                                           _scaled_K(target.K, target_size, depth_size),
                                           depth_size, cv2.CV_32FC1)
    return color_maps, depth_maps


def rectify_rgbd(rgb: np.ndarray, depth: np.ndarray, mask: np.ndarray, maps):
    """Keep only fully valid color support and discrete, unmodified axial depths."""
    color_maps, depth_maps = maps
    if mask.ndim == 3:
        mask = np.all(mask == 255, axis=2)
    else:
        mask = mask == 255
    valid = mask.astype(np.float32)
    color_valid = cv2.remap(valid, *color_maps, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0) >= 1 - 1e-6
    rectified = cv2.remap(rgb, *color_maps, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    rectified[~color_valid] = 0
    source_depth_valid = cv2.resize(valid, (DEPTH_WIDTH, DEPTH_HEIGHT), interpolation=cv2.INTER_AREA) >= 1 - 1e-6
    depth = np.where(source_depth_valid, depth, 0).astype(np.uint16)
    depth = cv2.remap(depth, *depth_maps, cv2.INTER_NEAREST,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    target_valid = cv2.resize(color_valid.astype(np.float32), (DEPTH_WIDTH, DEPTH_HEIGHT),
                              interpolation=cv2.INTER_AREA) >= 1 - 1e-6
    depth[~target_valid] = 0
    return rectified, depth


def _colmap_files(directory: Path) -> tuple[Path, Path]:
    for suffix in (".txt", ".bin"):
        paths = (directory / f"cameras{suffix}", directory / f"images{suffix}")
        if all(path.is_file() for path in paths):
            return paths
    raise FileNotFoundError(f"{directory}: need cameras/images in COLMAP TXT or BIN format")


def prepare_scene(scene_id: str, raw_root: str | Path, out_root: str | Path,
                  overwrite: bool = False, *, max_candidate_frames: int | None = FRAME_BUDGET,
                  frame_stride: int | None = None) -> dict:
    from .prepare import FORMAT_VERSION, PNG_COMPRESSION, is_prepared, sampling_metadata, select_candidates

    started = time.perf_counter()
    scene = scene_path(raw_root, scene_id).resolve()
    mesh = mesh_path(raw_root, scene_id).resolve()
    iphone = scene / "iphone"
    camera_file, image_file = _colmap_files(iphone / "colmap")
    rgb_video, mask_video, depth_file = iphone / "rgb.mkv", iphone / "rgb_mask.mkv", iphone / "depth.bin"
    files = [mesh, camera_file, image_file, rgb_video, mask_video, depth_file]
    source_files = []
    for path in files:
        stat = path.stat()
        source_files.append({"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    source_files[1]["sha256"], source_files[2]["sha256"] = _sha256(camera_file), _sha256(image_file)
    identity = {"dataset": "scannetpp_v2", "adapter_version": ADAPTER_VERSION,
                "source_root": str(Path(raw_root).resolve()), "mesh_path": str(mesh),
                "mesh_sha256": _sha256(mesh),
                "source_manifest_sha256": hashlib.sha256(json.dumps(source_files, sort_keys=True).encode()).hexdigest()}
    final = Path(out_root) / scene_id
    if final.resolve() == scene or scene in final.resolve().parents:
        raise ValueError(f"{final}: prepared output must be outside the raw scene directory")
    sampling = sampling_metadata(max_candidate_frames, frame_stride)
    if not overwrite and is_prepared(final):
        meta = json.loads((final / META_FILE).read_text())
        if (any(meta.get(key) != value for key, value in (identity | sampling).items())
                or meta.get("format_version") != FORMAT_VERSION
                or meta.get("depth_shift") != DEPTH_SHIFT):
            raise ValueError(f"{final}: prepared ScanNet++ source or format changed; use --overwrite")
        meta.update(link_scene_assets(scene_id, raw_root, final, "scannetpp100"))
        (final / META_FILE).write_text(json.dumps(meta, indent=1))
        return {"status": "skipped", **meta}
    cameras, images = read_cameras(camera_file), read_images(image_file)
    valid_images = [image for image in images if image["pose"] is not None]
    if not valid_images:
        raise ValueError(f"{scene}: no finite rigid COLMAP poses")
    for image in valid_images:
        if image["camera_id"] not in cameras:
            raise ValueError(f"{image_file}: unknown camera ID {image['camera_id']}")
    ids = select_candidates([image["frame_id"] for image in valid_images], max_candidate_frames, frame_stride)
    selected_ids = set(ids.tolist())
    selected = {image["frame_id"]: image for image in valid_images if image["frame_id"] in selected_ids}
    target = cameras[valid_images[0]["camera_id"]]
    depths, total_frames, depth_codec = read_selected_depth(depth_file, ids)
    index_time = time.perf_counter() - started
    tmp = final.parent / f".{scene_id}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        (tmp / "color").mkdir(parents=True)
        (tmp / "depth").mkdir()
        assets = link_scene_assets(scene_id, raw_root, tmp, "scannetpp100")
        maps = {}
        written = empty = 0
        with closing(_selected_video_frames(rgb_video, ids)) as colors, closing(_selected_video_frames(mask_video, ids)) as masks:
            for (fid, rgb), (mask_id, mask) in zip(colors, masks, strict=True):
                if fid != mask_id:
                    raise ValueError(f"{scene}: color/mask frame IDs do not match")
                camera = cameras[selected[fid]["camera_id"]]
                expected_shape = (camera.height, camera.width)
                if rgb.shape[:2] != expected_shape or mask.shape[:2] != expected_shape:
                    raise ValueError(f"{scene} frame {fid}: video dimensions disagree with COLMAP {expected_shape}")
                if camera.camera_id not in maps:
                    maps[camera.camera_id] = rectification_maps(camera, target)
                rgb, depth = rectify_rgbd(rgb, depths.pop(fid), mask, maps[camera.camera_id])
                empty += int(not depth.any())
                for array, relpath, suffix, options in ((rgb, color_relpath(fid), ".jpg", [cv2.IMWRITE_JPEG_QUALITY, 95]),
                                                         (depth, depth_relpath(fid), ".png", [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])):
                    ok, encoded = cv2.imencode(suffix, array, options)
                    if not ok:
                        raise OSError(f"{scene} frame {fid}: {suffix} encoding failed")
                    (tmp / relpath).write_bytes(encoded.tobytes())
                    written += encoded.nbytes
        np.save(tmp / FRAME_IDS_FILE, ids)
        np.save(tmp / POSES_FILE, np.asarray([selected[int(fid)]["pose"] for fid in ids]))
        written += (tmp / FRAME_IDS_FILE).stat().st_size + (tmp / POSES_FILE).stat().st_size
        target_depth_K = _scaled_K(target.K, (target.width, target.height), (DEPTH_WIDTH, DEPTH_HEIGHT))
        meta = {"format_version": FORMAT_VERSION, "scene_id": scene_id, **identity, **assets,
                "source_files": source_files, "sensor_name": "ScanNet++ v2 iPhone LiDAR",
                "color_intrinsics": {"K": target.K.tolist(), "width": target.width, "height": target.height},
                "depth_intrinsics": {"K": target_depth_K.tolist(), "width": DEPTH_WIDTH, "height": DEPTH_HEIGHT},
                "color_extrinsic": np.eye(4).tolist(), "depth_extrinsic": np.eye(4).tolist(),
                "pose_convention": "camera_to_world_opencv", "depth_shift": DEPTH_SHIFT,
                "depth_codec": depth_codec, "num_frames_total": total_frames,
                "num_frames_colmap": len(images), "num_frames_valid_pose": len(valid_images),
                **sampling,
                "num_candidates": len(ids), "num_candidates_empty_depth": empty,
                "frame_ids": ids.tolist(), "source_camera_ids": sorted(maps),
                "rectification": {"camera_model": "PINHOLE", "target_camera_id": target.camera_id,
                                  "colmap_principal_point_offset": -0.5, "depth_interpolation": "nearest",
                                  "invalid_mask_policy": "fully_valid_rgb_support_and_depth_footprint"},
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
