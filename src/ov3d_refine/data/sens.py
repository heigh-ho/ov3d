from __future__ import annotations

import hashlib
import os
import struct
import zlib
from dataclasses import dataclass

import numpy as np

SENS_VERSION = 4
COLOR_COMPRESSION_JPEG = 2
DEPTH_COMPRESSION_ZLIB = 1

_PREFIX = struct.Struct("<IQ")
_MATRICES = struct.Struct("<64f")
_HEADER_TAIL = struct.Struct("<ii4IfQ")
_FRAME_HDR = struct.Struct("<16f4Q")
_IMU_RECORD_BYTES = 128


@dataclass
class SensIndex:
    path: str
    sensor_name: str
    color_intrinsic: np.ndarray
    color_extrinsic: np.ndarray
    depth_intrinsic: np.ndarray
    depth_extrinsic: np.ndarray
    color_compression: int
    depth_compression: int
    color_width: int
    color_height: int
    depth_width: int
    depth_height: int
    depth_shift: float
    header_sha256: str
    file_size: int
    offsets: np.ndarray
    color_bytes: np.ndarray
    depth_bytes: np.ndarray
    poses: np.ndarray
    num_imu: int

    @property
    def num_frames(self) -> int:
        return int(self.offsets.shape[0])

    @property
    def pose_valid(self) -> np.ndarray:
        return np.isfinite(self.poses).all(axis=(1, 2))


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    buf = os.pread(fd, size, offset)
    while len(buf) < size:
        more = os.pread(fd, size - len(buf), offset + len(buf))
        if not more:
            raise ValueError(f"unexpected end of file at byte {offset + len(buf)}")
        buf += more
    return buf


def index_sens(path: str | os.PathLike) -> SensIndex:
    path = os.fspath(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        file_size = os.fstat(fd).st_size
        version, strlen = _PREFIX.unpack(_pread_exact(fd, _PREFIX.size, 0))
        if version != SENS_VERSION:
            raise ValueError(f"{path}: .sens version {version}, expected {SENS_VERSION}")
        header_len = _PREFIX.size + strlen + _MATRICES.size + _HEADER_TAIL.size
        header = _pread_exact(fd, header_len, 0)
        sensor_name = header[_PREFIX.size:_PREFIX.size + strlen].decode("ascii", errors="replace")
        o = _PREFIX.size + strlen
        mats = np.asarray(_MATRICES.unpack_from(header, o), np.float64).reshape(4, 4, 4)
        ccomp, dcomp, cw, ch, dw, dh, shift, n = _HEADER_TAIL.unpack_from(header, o + _MATRICES.size)

        offsets = np.empty(n, np.int64)
        cbytes = np.empty(n, np.int64)
        dbytes = np.empty(n, np.int64)
        poses = np.empty((n, 16), np.float32)
        o = header_len
        for i in range(n):
            rec = _FRAME_HDR.unpack(_pread_exact(fd, _FRAME_HDR.size, o))
            offsets[i], cbytes[i], dbytes[i] = o, rec[18], rec[19]
            poses[i] = rec[:16]
            o += _FRAME_HDR.size + rec[18] + rec[19]
        (num_imu,) = struct.unpack("<Q", _pread_exact(fd, 8, o))
        if o + 8 + _IMU_RECORD_BYTES * num_imu != file_size:
            raise ValueError(f"{path}: frame walk ends at {o} with {num_imu} IMU records, "
                             f"inconsistent with file size {file_size}")
    finally:
        os.close(fd)
    return SensIndex(
        path=path, sensor_name=sensor_name,
        color_intrinsic=mats[0], color_extrinsic=mats[1], depth_intrinsic=mats[2], depth_extrinsic=mats[3],
        color_compression=int(ccomp), depth_compression=int(dcomp),
        color_width=int(cw), color_height=int(ch), depth_width=int(dw), depth_height=int(dh),
        depth_shift=float(shift), header_sha256=hashlib.sha256(header).hexdigest(), file_size=int(file_size),
        offsets=offsets, color_bytes=cbytes, depth_bytes=dbytes,
        poses=poses.astype(np.float64).reshape(n, 4, 4), num_imu=int(num_imu),
    )


def _check_frame(index: SensIndex, i: int) -> int:
    if not 0 <= i < index.num_frames:
        raise IndexError(f"frame {i} out of range [0, {index.num_frames})")
    return int(i)


def _read_payload(index: SensIndex, offset: int, size: int) -> bytes:
    fd = os.open(index.path, os.O_RDONLY)
    try:
        return _pread_exact(fd, size, offset)
    finally:
        os.close(fd)


def read_color_bytes(index: SensIndex, i: int) -> bytes:
    i = _check_frame(index, i)
    return _read_payload(index, int(index.offsets[i]) + _FRAME_HDR.size, int(index.color_bytes[i]))


def read_depth(index: SensIndex, i: int) -> np.ndarray:
    i = _check_frame(index, i)
    if index.depth_compression != DEPTH_COMPRESSION_ZLIB:
        raise NotImplementedError(f"depth compression {index.depth_compression} (only zlib_ushort=1)")
    off = int(index.offsets[i]) + _FRAME_HDR.size + int(index.color_bytes[i])
    raw = zlib.decompress(_read_payload(index, off, int(index.depth_bytes[i])))
    expected = 2 * index.depth_width * index.depth_height
    if len(raw) != expected:
        raise ValueError(f"frame {i}: depth payload decompresses to {len(raw)} bytes, expected {expected}")
    return np.frombuffer(raw, "<u2").reshape(index.depth_height, index.depth_width).astype(np.uint16)
