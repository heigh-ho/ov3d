from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import operator
import os
import re
import tempfile
import threading
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from ..config import get as cfg_get
from ..types import PackedPredictions
from .npz import savez_compressed

CACHE_FORMAT = 2
KINDS = ("yoloe",)
# Configuration entries hashed for each kind's config_subset_sha256.
CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "yoloe": ("models.imgsz", "models.batch", "models.confidence", "models.max_det", "data.vocabulary"),
}

_HEX64 = re.compile(r"[0-9a-f]{64}")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
_MISSING = object()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=None)
def _memo_sha256(real_path: str, size: int, mtime_ns: int) -> str:
    return sha256_file(real_path)


def checkpoint_sha256(path: str | os.PathLike) -> str:
    real = os.path.realpath(path)
    st = os.stat(real)
    return _memo_sha256(real, st.st_size, st.st_mtime_ns)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, os.PathLike):
        return os.fspath(obj)
    raise TypeError(f"not JSON-serialisable in a cache key: {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default, allow_nan=False)


def config_subset_hash(cfg: Mapping, keys: tuple[str, ...]) -> str:
    """SHA-256 of the requested configuration entries."""
    values = {}
    for k in keys:
        v = cfg_get(cfg, k, _MISSING)
        if v is _MISSING:
            raise KeyError(f"config entry {k!r} is part of the cache key but missing from the config")
        values[k] = v
    return sha256_bytes(canonical_json(values).encode())


class CanonicalParams(dict):
    """A key's params as their JSON round trip, with their canonical JSON text. Keys that share their params (those
    of one ``key_factory``: a YOLOE key's params are the model provenance, 10 KB of JSON) share one."""

    def __init__(self, params: Mapping[str, Any]):
        super().__init__(json.loads(canonical_json(dict(params))))
        self.text = canonical_json(dict(self))


@dataclass(frozen=True)
class ArtifactKey:
    kind: str
    scene_id: str
    frame_id: int
    input_sha256: str
    input_decoder: str
    input_resolution: tuple[int, int]
    model_id: str
    model_commit: str
    checkpoint_sha256: str
    params: Mapping[str, Any] = field(default_factory=dict)
    config_subset_sha256: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if not _SAFE_NAME.fullmatch(self.scene_id):
            raise ValueError(f"unsafe scene id {self.scene_id!r}")

        if operator.index(self.frame_id) < 0:
            raise ValueError("frame_id must be >= 0")

        if not isinstance(self.params, CanonicalParams):
            object.__setattr__(self, "params", CanonicalParams(self.params))
        for name in ("input_sha256", "checkpoint_sha256", "config_subset_sha256"):
            if not _HEX64.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be a lowercase sha256 hex digest of content, "
                                 f"got {getattr(self, name)!r}")
        w, h = self.input_resolution
        if operator.index(w) <= 0 or operator.index(h) <= 0:
            raise ValueError(f"bad input_resolution {self.input_resolution}")
        if not (self.input_decoder and self.model_id and self.model_commit):
            raise ValueError("input_decoder, model_id and model_commit must be non-empty")

    def __hash__(self) -> int:
        return hash(self.digest)

    def components(self) -> dict[str, Any]:
        return {
            "format": CACHE_FORMAT,
            "kind": self.kind,
            "scene_id": self.scene_id,
            "frame_id": int(self.frame_id),
            "input_sha256": self.input_sha256,
            "input_decoder": self.input_decoder,
            "input_resolution": [int(x) for x in self.input_resolution],
            "model_id": self.model_id,
            "model_commit": self.model_commit,
            "checkpoint_sha256": self.checkpoint_sha256,
            "params": dict(self.params),
            "config_subset_sha256": self.config_subset_sha256,
        }

    def to_json(self) -> str:
        """canonical_json(components()), memoised (the key is immutable): it is needed for the file name and again
        to verify the entry. Canonical JSON joins the members' canonical texts in key order, so the params' text is
        reused rather than serialised again."""
        text = self.__dict__.get("_json")
        if text is None:
            members = {name: canonical_json(value) for name, value in self.components().items() if name != "params"}
            members["params"] = self.params.text
            text = "{" + ",".join(f"{canonical_json(name)}:{members[name]}" for name in sorted(members)) + "}"
            object.__setattr__(self, "_json", text)
        return text

    @property
    def digest(self) -> str:
        value = self.__dict__.get("_digest")
        if value is None:
            value = sha256_bytes(self.to_json().encode())
            object.__setattr__(self, "_digest", value)
        return value


def key_factory(kind: str, cfg: Mapping, **fields: Any) -> Callable[..., ArtifactKey]:
    """The keys of ``kind`` under ``cfg`` that share ``fields``: the returned function makes one from the remaining
    fields. What the keys share (the configuration subset's hash, the params' canonical form) is made once, here."""
    keys = CONFIG_KEYS[kind]
    if cfg["data"]["custom_classes"] is not None:
        keys = (*keys, "data.custom_classes")
    if "params" in fields:
        fields["params"] = CanonicalParams(fields["params"])
    digest = config_subset_hash(cfg, keys)
    return functools.partial(ArtifactKey, kind=kind, config_subset_sha256=digest, **fields)


def atomic_write(path: str | os.PathLike, write: Callable[[Any], None]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise
    return path


@lru_cache(maxsize=512)
def _array_layout(header: bytes):
    """Parse repeated NumPy headers once. Only fixed-size, non-object arrays use the buffer path."""
    stream = io.BytesIO(header)
    if np.lib.format.read_magic(stream) != (1, 0):
        return None
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if dtype.hasobject or fortran:
        return None
    return shape, dtype


def _read_array(data: bytes) -> np.ndarray:
    # The v1 NPY header has an 8-byte magic/version followed by its 2-byte little-endian length.
    if data.startswith(np.lib.format.magic(1, 0)):
        offset = 10 + int.from_bytes(data[8:10], "little")
        layout = _array_layout(data[:offset])
        if layout is not None:
            shape, dtype = layout
            # Keep the writable arrays callers got from np.load, independent of the archive buffer.
            return np.frombuffer(data, dtype, offset=offset).reshape(shape).copy()
    return np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)


class ArtifactCache:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)
        self.stats = {"hits": 0, "misses": 0, "writes": 0}
        self._lock = threading.Lock()  # lookups and writes run on I/O threads

    def has_yoloe_entries(self, scenes: list[str], params: Mapping[str, Any]) -> bool:
        """Whether a selected scene already has a frame prediction whose key has these ``params`` (None: not among the
        key's) when the run starts. Only the entries of a scene's first cached frame are read, one per setting it was
        predicted with."""
        for scene in scenes:
            if not _SAFE_NAME.fullmatch(scene):
                continue
            entries = [(int(m[1]), path) for path in (self.root / "yoloe" / scene).glob("*.npz")
                       if (m := re.fullmatch(r"([0-9]{6,})_[0-9a-f]{64}\.npz", path.name)) and path.is_file()]
            first = min((frame for frame, _ in entries), default=None)
            for path in (path for frame, path in entries if frame == first):
                try:
                    with np.load(path, allow_pickle=False) as z:
                        stored = json.loads(str(z["key_json"]))["params"]
                except (OSError, ValueError, KeyError, zipfile.BadZipFile):
                    continue  # (reported if the run reads it)
                if all(stored.get(name) == value for name, value in params.items()):
                    return True
        return False

    def _count(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self.stats[name] += delta

    def path_for(self, key: ArtifactKey) -> Path:
        return self.root / key.kind / key.scene_id / f"{int(key.frame_id):06d}_{key.digest}.npz"

    @staticmethod
    def mask_grid(key: ArtifactKey) -> tuple[int, int]:
        """(h, w) of a YOLOE entry's masks: the native grid of its input image (models/yoloe.py)."""
        from ..models.yoloe import native_mask_shape

        w, h = (int(x) for x in key.input_resolution)
        return native_mask_shape(h, w, int(key.params["imgsz"]))

    def put_yoloe(self, key: ArtifactKey, prediction: PackedPredictions) -> Path:
        self._check_kind(key, "yoloe")
        h, w = self.mask_grid(key)
        if prediction.frame_id != key.frame_id:
            raise ValueError("prediction frame_id does not match cache key")
        if (prediction.height, prediction.width) != (h, w):
            raise ValueError(f"masks {(prediction.height, prediction.width)} do not match original image {(h, w)}")
        masks, scores, class_scores = _validated(prediction)
        arrays = {
            "mask_shape": np.asarray((len(scores), h, w), np.int64),
            "masks_packed": masks,
            "scores": scores,
            "class_scores": class_scores,
        }
        return self._store(key, arrays)

    def get_yoloe(self, key: ArtifactKey) -> PackedPredictions | None:
        self._check_kind(key, "yoloe")
        z = self._load(key)
        if z is None:
            return None
        n, h, w = (int(x) for x in z["mask_shape"])
        if n < 0 or (h, w) != self.mask_grid(key):
            raise ValueError("cached mask dimensions do not match cache key")
        prediction = PackedPredictions(key.frame_id, h, w, z["masks_packed"], z["scores"], z["class_scores"])
        return PackedPredictions(key.frame_id, h, w, *_validated(prediction))

    @staticmethod
    def _check_kind(key: ArtifactKey, kind: str) -> None:
        if key.kind != kind:
            raise ValueError(f"expected a {kind!r} key, got {key.kind!r}")

    def _store(self, key: ArtifactKey, arrays: dict[str, np.ndarray]) -> Path:
        arrays = {"key_json": np.array(key.to_json()), **arrays}
        data = io.BytesIO()
        savez_compressed(data, arrays)
        path = atomic_write(self.path_for(key), lambda f: f.write(data.getbuffer()))
        self._count("writes")
        return path

    def _load(self, key: ArtifactKey) -> dict[str, np.ndarray] | None:
        path = self.path_for(key)
        try:
            data = path.read_bytes()
        except FileNotFoundError:
            self._count("misses")
            return None
        # Buffer the small archive to avoid repeated file seeks. ZipFile checks each member's CRC.
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            arrays = {k: _read_array(archive.read(k + ".npy"))
                      for k in ("key_json", "mask_shape", "masks_packed", "scores", "class_scores")}
        if str(arrays.pop("key_json")) != key.to_json():
            raise RuntimeError(f"cache entry {path} was written for a different key")
        self._count("hits")
        return arrays


def _validated(p: PackedPredictions) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check a packed prediction (shapes, value ranges) and return canonical (masks, scores, class_scores)."""
    n = len(p.scores)
    row_bytes = (p.height * p.width + 7) // 8
    masks = np.ascontiguousarray(p.masks_packed, np.uint8).reshape(n, row_bytes) if n else \
        np.zeros((0, row_bytes), np.uint8)
    scores = np.asarray(p.scores, np.float32)
    class_scores = np.asarray(p.class_scores, np.float32)
    if p.height <= 0 or p.width <= 0:
        raise ValueError("masks must have positive image dimensions")
    if scores.shape != (n,):
        raise ValueError("scores must have shape (N,)")
    if not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("scores must be finite and in [0, 1]")
    if (class_scores.ndim != 2 or class_scores.shape[0] != n or class_scores.shape[1] < 1
            or not np.isfinite(class_scores).all() or (class_scores < 0).any() or (class_scores > 1).any()):
        raise ValueError("class_scores must be finite (N, C) values in [0, 1] with C >= 1")
    return masks, scores, class_scores
