"""Scene pipeline: Python runs YOLOE, the C++ core (``ov3d_refine._core``) does everything else.

``start_scene`` creates a C++ ``Scene`` whose background thread immediately loads the mesh and
computes superpoints, the KNN graph, layout roles and the partition check, and projects the frames
into the mesh from their depth maps (while the superpoints are made). Meanwhile
Python decodes candidate images on an I/O thread pool (or replays cached
predictions), runs YOLOE batch by batch and streams every prediction into the scene, where it is
distilled into compact per-view evidence while the GPU works on the next batch.
``PendingScene.finish`` waits for the C++ side, which then runs SAI3D, consensus, score priors and
fusion. ``run_scene`` does both steps; batch runs overlap one scene's C++ tail with the next
scene's GPU work.
"""
from __future__ import annotations

import functools
import io
import json
import os
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from . import _core
from .config import config_hash, save_resolved
from .data.hierarchy import subordinate_prior
from .data.labels import get_instance_classes, get_vocabulary
from .data.prepared import prepared_asset
from .data.rooms import room_likelihood
from .data.scannet import geometry_identity, load_frameset
from .data.size_priors import size_prior_table
from .models.calibration import calibrate, odds_factors
from .models.yoloe import YoloE
from .predictions import GLOBAL_HYPOTHESIS_LIMIT, MASK_FORMAT, read_output_task
from .runtime.cache import ArtifactCache, key_factory, sha256_bytes
from .runtime.npz import savez_compressed
from .runtime.timing import StageTimer, cuda_sync
from .runtime.workers import cpu_workers
from .top1_calibration import calibrate_outputs, class_factors
from .types import PackedPredictions, RunLedger

CV2_DECODER = "cv2:IMREAD_COLOR|IMREAD_IGNORE_ORIENTATION:BGR2RGB"
CV2_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
SAI3D_UPSTREAM_COMMIT = "1d9a6a2393c5005276c28cb9eb95391d799d1279"
MAX_FRAME_WORKERS = 32  # upper bound on concurrently distilled frames per scene
STAGING_FRAMES = 64  # letterboxes per pinned staging buffer (a whole number of batches): bounds pinned memory per scene
LAYOUT_ROLES = ("floor", "ceiling", "wall")  # cpp/include/ov3d/layout.hpp LayoutRole order
# Analysis only: OV3D_DIAGNOSTICS=1 keeps every region's intermediate class evidence (SceneConfig::diagnostics) and
# writes it to <scene>/diagnostics.npz next to the predictions. Off by default (it costs time and disk space).
DIAGNOSTICS = os.environ.get("OV3D_DIAGNOSTICS", "0") == "1"


@dataclass
class Models:
    yoloe: YoloE
    device: torch.device
    load_time_s: float = 0.0
    text_times: dict[str, float] = field(default_factory=dict)
    verify_inputs: bool = True


def load_models(cfg: dict, device: str | None = None, *, lazy: bool = False, verify_inputs: bool = True) -> Models:
    """``lazy``: YOLOE loads its model when it letterboxes its first frame (YoloE: cached replay may never need it)."""
    dev = torch.device(device or cfg["models"]["device"])
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        dev = torch.device("cuda", torch.cuda.current_device())
    started = time.perf_counter()
    yoloe = YoloE(cfg, dev, lazy=lazy)
    cuda_sync()
    return Models(yoloe=yoloe, device=dev, load_time_s=time.perf_counter() - started,
                  text_times=yoloe.text_times, verify_inputs=verify_inputs)


def layout_classes(class_names: list[str]) -> dict[str, int]:
    """Vocabulary index of each layout role (LAYOUT_ROLES); roles absent from the vocabulary are skipped."""
    return {role: class_names.index(role) for role in LAYOUT_ROLES if role in class_names}


def _class_cosines(models: Models) -> np.ndarray:
    """Cosines [C x C] of the vocabulary's classes in YOLOE's text-embedding space: a class embedding is the
    normalised mean of its unit prompt embeddings (the prompts YOLOE classifies with). Computed once per model
    (read-only)."""
    yoloe = models.yoloe
    cached = getattr(yoloe, "class_cosines", None)
    if cached is None:
        with np.load(yoloe.prompt_path) as data:
            if models.verify_inputs and [str(n) for n in data["names"]] != list(yoloe.prompts):
                raise ValueError(f"{yoloe.prompt_path}: prompt embeddings do not match the configured prompts")
            emb = data["embeddings"].reshape(-1, data["embeddings"].shape[-1]).astype(np.float64)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        centre = np.zeros((len(yoloe.class_names), emb.shape[1]))
        np.add.at(centre, yoloe.prompt_owner, emb)
        centre /= np.linalg.norm(centre, axis=1, keepdims=True)
        cos = centre @ centre.T
        cos.setflags(write=False)
        cached = yoloe.class_cosines = cos
    return cached


SIBLING_COSINE = 0.75  # classes at least this close in the text-embedding space are siblings (class_ambiguity)


def class_ambiguity(models: Models) -> float:
    """Mean number of siblings per class of the vocabulary: the other classes within SIBLING_COSINE of it in YOLOE's
    text-embedding space (ScanNet200: 1.03, the ScanNet++ top-100 classes: 0.44, Replica: 0.16).

    An object's views give evidence to the siblings of its class too ('chair': 'office chair', 'armchair', 'seat'),
    so the more siblings the classes of a vocabulary have, the more of the classes labelled in a scene are not in it.
    ``semantics.class_presence`` is scaled by it: the labels of a coarse vocabulary are verified leniently.
    """
    cos = _class_cosines(models)
    return float(((cos >= SIBLING_COSINE).sum() - len(cos)) / len(cos))


def class_relatedness(models: Models) -> np.ndarray:
    """Hub-centred non-negative relatedness of the vocabulary's classes in YOLOE's text-embedding space.

    R[k, c] = max(0, cos(e_k, e_c) - mean_{k' != c} cos(e_k', e_c)), R[c, c] = 0 (_class_cosines): the hub correction
    of CSLS clipped at zero so context only supports related classes and never votes against unrelated ones. Computed
    once per model (read-only).
    """
    yoloe = models.yoloe
    cached = getattr(yoloe, "class_relatedness", None)
    if cached is None:
        cos = _class_cosines(models)
        num_classes = len(cos)
        hub = (cos.sum(axis=0) - 1.0) / max(num_classes - 1, 1)
        relatedness = np.ascontiguousarray(np.maximum(cos - hub[None, :], 0.0))
        np.fill_diagonal(relatedness, 0.0)
        relatedness.setflags(write=False)
        cached = yoloe.class_relatedness = relatedness
    return cached


@functools.lru_cache(maxsize=None)
def _class_tables(vocabulary: str, custom: tuple[str, ...] | None, rho: float,
                  scannetpp_instance_classes: int = 84) -> tuple[list[str], dict]:
    """(class names, scene_config's per-class arrays) of a vocabulary: built once per run, read-only."""
    custom_classes = None if custom is None else list(custom)
    class_ids, class_names = get_vocabulary(vocabulary, custom_classes)
    instance_ids, _ = get_instance_classes(vocabulary, custom_classes,
                                           scannetpp_instance_classes=scannetpp_instance_classes)
    tables = {
        # Per-class multipliers of the region evidence after the room factor (empty: none), a decision prior from
        # the class hierarchy (data/hierarchy.py; custom vocabularies: none).
        "class_prior": (subordinate_prior(class_names, rho)
                        if rho < 1 and custom is None else np.zeros(0, np.float64)),
        "class_ids": np.asarray(class_ids, np.int64),
        "hypothesis_classes": np.isin(class_ids, instance_ids).astype(np.int64),
        "size_ranges": (np.full((len(class_names), 8), np.nan) if custom is not None else
                        np.ascontiguousarray(size_prior_table(
                            class_names, allow_missing=vocabulary in ("replica51", "scannetpp100")), np.float64)),
        "room_likelihood": (np.ones((len(class_names), 1), np.float64) if custom is not None else
                            np.ascontiguousarray(room_likelihood(class_names), np.float64)),
    }
    for table in tables.values():
        table.setflags(write=False)
    return class_names, tables


def _configured_class_tables(cfg: dict) -> tuple[list[str], dict]:
    data = cfg["data"]
    custom = data["custom_classes"]
    return _class_tables(data["vocabulary"], None if custom is None else tuple(custom),
                         float(cfg["semantics"]["subordinate_prior"]), data["scannetpp_instance_classes"])


def top1_class_factors(cfg: dict, scene_result: dict | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    """Class IDs and score factors for a fixed table or a standalone transductive scene."""
    if cfg["semantics"]["top1_calibration_table"] is None or cfg["inference"]["task"] not in ("all", "instance-top1"):
        return None
    class_names, tables = _configured_class_tables(cfg)
    factors = class_factors(cfg, class_names, tables["size_ranges"], scene_result)
    return None if factors is None else (tables["class_ids"], factors)


def scene_config(cfg: dict, scene_id: str, models: Models | None = None) -> dict:
    """Flat parameter dictionary of ``_core.scene.Scene`` (see cpp/python/bind_scene.cpp).

    The object context (``semantics.object_context`` > 0) and the class presence verification of the semantic labels
    (``semantics.class_presence`` > 0) need ``models`` for YOLOE's prompt embeddings. Only ``scene_id`` differs
    between the scenes of a run: the per-class tables are built once (_class_tables).
    """
    task = cfg["inference"]["task"]
    sem = cfg["semantics"]
    presence = float(sem["class_presence"]) if task in ("all", "semantic") else 0.0
    need_context_scores = (task != "semantic" or presence > 0) and bool(sem["context_score"])
    semantic_decisions = task in ("all", "semantic", "instance-top1") or sem["semantic_agreement"]
    object_context = (semantic_decisions or need_context_scores) and float(sem["object_context"]) > 0
    if object_context and models is None:
        raise ValueError("semantics.object_context needs the YOLOE prompt embeddings (models)")
    if presence > 0 and models is None:
        raise ValueError("semantics.class_presence needs the YOLOE prompt embeddings (models)")
    v, g, lc = cfg["views"], cfg["geometry"], cfg["layout"]
    sc, cc, sem = cfg["instances"]["sai3d"], cfg["instances"]["consensus"], cfg["semantics"]
    class_names, tables = _configured_class_tables(cfg)
    roles = layout_classes(class_names) if lc["enabled"] else {}
    # The classes of the semantic labels are verified against the scene's pre-NMS region scores, the more strictly
    # the more sibling classes the vocabulary's classes have (cpp/include/ov3d/scene.hpp class_presence). The layout
    # classes are not: a room's floor, ceiling and walls are surfaces rather than objects, with weak instances.
    class_presence = np.zeros(0, np.float64)
    if presence > 0:
        presence = min(presence * class_ambiguity(models), float(np.nextafter(1.0, 0.0)))
        if presence > 0:
            class_presence = np.full(len(class_names), presence)
            class_presence[list(layout_classes(class_names).values())] = 0.0
    angle = float(lc["angle_deg"])
    iou_power = {True: 2, "linear": 1, False: 0}[sem["iou_weight"]]
    return {
        "scene_id": scene_id,
        "output_task": task,
        "extent_validation": cfg["inference"].get("extent_validation", False),
        # Frames distilled concurrently.
        "max_frame_workers": int(max(1, min(_core.get_num_threads(), MAX_FRAME_WORKERS))),
        "segmentator_kthresh": float(g["segmentator_kthresh"]),
        "segmentator_min_verts": int(g["segmentator_min_verts"]),
        "depth_tolerance_m": float(v["depth_tolerance_m"]),
        "owner_area_power": float(v["owner_area_power"]),
        "depth_gate_m": float(v["mask_depth_gate_m"]),
        "layout_enabled": bool(roles),
        "layout_angle_deg": angle,
        "layout_floor_tol_m": float(lc["floor_tol_m"]),
        "layout_ceiling_tol_m": float(lc["ceiling_tol_m"]),
        "layout_wall_min_height_m": float(lc["wall_min_height_m"]),
        "layout_class": [int(roles.get(role, -1)) for role in LAYOUT_ROLES],
        "layout_confidence": float(lc["confidence"]),
        "layout_unobserved_fallback": bool(lc["unobserved_fallback"]),
        "knn_k": int(sc["knn_k"]),
        "thres_connect": [float(t) for t in sc["thres_connect"]],
        "max_neighbor_distance": int(sc["max_neighbor_distance"]),
        "geom_cc": bool(sc["geom_cc"]),
        "depth_rtol": float(sc["depth_rtol"]),
        "consensus_enabled": bool(cc["enabled"]),
        "consensus_refine": bool(cc["refine"]),
        "preserve_expanded_seeds": bool(cc["preserve_expanded_seeds"]),
        "preserve_expanded_lifts_max_iou": float(cc["preserve_expanded_lifts_max_iou"]),
        "match_iou": float(cc["match_iou"]),
        "theta": float(cc["theta"]),
        "smooth_angle_deg": float(cc["smooth_angle_deg"]),
        "hierarchy": bool(cc["hierarchy"]),
        "lift": bool(cc["lift"]),
        "lift_min_cover": float(cc["lift_min_cover"]),
        "lift_weight": float(cc["lift_weight"]),
        "complete_unobserved": bool(cc["complete_unobserved"]),
        "rank_weight": bool(sem["rank_weight"]),
        "class_conc_power": float(sem["class_conc_power"]),
        "presence_conc_power": -1.0 if sem["presence_conc_power"] is None else float(sem["presence_conc_power"]),
        "class_nms": bool(sem["class_nms"]),
        "nms_sigma": float(sem["nms_sigma"]),
        "nms_contain_alpha": float(sem["nms_contain_alpha"]),
        "iou_power": iou_power,
        "iou_mass_power": iou_power if sem.get("iou_mass_power") is None else sem["iou_mass_power"],
        "power_mean": bool(sem["power_mean"]),
        "view_share_power": float(sem["view_share_power"]),
        "quality_shrink": bool(sem["quality_shrink"]),
        "visible_ref": float(sem["visible_ref"]),
        "mask_quality": bool(sem["mask_quality"]),
        "size_strength": float(sem["size_strength"]),
        "size_dof": float(sem["size_dof"]),
        "room_context": bool(sem["room_context"]),
        "context_beta": float(sem["context_beta"]),
        "object_context": float(sem["object_context"]),
        "object_context_sigma": float(sem["object_context_sigma"]),
        "object_context_tau": float(sem["object_context_tau"]),
        "context_score": bool(sem["context_score"]),
        "pool_strength": float(sem["pool_strength"]),
        "pool_sigma": float(sem["pool_sigma"]),
        "pool_kappa": float(sem["pool_kappa"]),
        "top1_size_ref": float(sem["top1_size_ref"]),
        "top1_size_power": float(sem["top1_size_power"]),
        "class_prior": tables["class_prior"],
        "semantic_agreement": bool(sem["semantic_agreement"]),
        "sem_agree_floor": float(sem["sem_agree_floor"]),
        "top1_joint_nms": sem["top1_joint_nms"],
        "lift_rank_weight": -1.0 if sem["lift_rank_weight"] is None else float(sem["lift_rank_weight"]),
        "lift_labels": bool(sem["lift_labels"]),
        "leaf_evidence": bool(sem["leaf_evidence"]),
        "neighbor_strength": float(sem["neighbor_strength"]),
        "complete_unobserved_semantic": bool(sem["complete_unobserved"]),
        "class_presence": class_presence,
        "class_ids": tables["class_ids"],
        # The all-class submission: the scene's best mask/class pairs of the instance classes after class NMS.
        "hypothesis_limit": 300 if task == "instance-top300" else GLOBAL_HYPOTHESIS_LIMIT,
        "hypothesis_classes": tables["hypothesis_classes"],
        "size_ranges": tables["size_ranges"],
        "room_likelihood": tables["room_likelihood"],
    } | ({"class_relatedness": class_relatedness(models)} if object_context else {})


# ------------------------------------------------------------------------------------- frame I/O
_POOL_LOCK = threading.Lock()
_POOLS: dict[str, ThreadPoolExecutor] = {}


def _pool(name: str, workers: int) -> ThreadPoolExecutor:
    """The process's thread pool ``name``, made on first use."""
    with _POOL_LOCK:
        pool = _POOLS.get(name)
        if pool is None:
            pool = _POOLS[name] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=f"ov3d-{name}")
        return pool


def io_pool() -> ThreadPoolExecutor:
    """Shared pool for image decoding and letterboxing and cache reads/writes (all release the GIL)."""
    return _pool("io", max(2, min(16, _core.get_num_threads())))


def _forget_pools() -> None:
    # A fork()ed child inherits the executors but none of their threads: work submitted to them would never
    # run. The child creates its own pools on first use.
    global _POOL_LOCK, _POOLS
    _POOL_LOCK, _POOLS = threading.Lock(), {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_pools)


def _decode(data: bytes, path: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, np.uint8), CV2_FLAGS) if data else None
    if image is None:
        raise OSError(f"cannot decode colour image {path}")
    return image


_DECODED = threading.local()  # per I/O thread: the image it decoded its previous frame into (_decode_file)
_IMREAD_INTO = "dst" in (cv2.imread.__doc__ or "")  # cv2.imread(filename, dst, flags) (OpenCV >= 4.11)
_UNWRITTEN = np.array([1, 254, 3], np.uint8)  # the last pixel of a reused image until a decode writes it
_EOI = b"\xff\xd9"  # the JPEG end-of-image marker


def _decode_file(data: bytes, path: str) -> np.ndarray:
    """``data`` (the bytes of the file ``path``) decoded like _decode, by cv2.imread (the same decoder) into the image
    this thread decoded its previous frame into, or into a new one of the JPEG header's size (_imread_into); anything
    else is decoded by _decode. The image is valid until the thread's next call.

    Which of the two decodes a file depends on the file alone, not on what the thread decoded before: for a corrupt
    JPEG that both still decode, imread (file source) and imdecode (memory source) can differ in a few pixels."""
    if data.endswith(_EOI):
        image = _imread_into(path)
        if image is None and _IMREAD_INTO:
            size = _jpeg_size(data)
            current = getattr(_DECODED, "image", None)
            if size is not None and (current is None or current.shape[1::-1] != size):
                _DECODED.image = np.empty((size[1], size[0], 3), np.uint8)
                image = _imread_into(path)
        if image is not None:
            return image
    return _decode(data, path)


def _imread_into(path: str) -> np.ndarray | None:
    """The file ``path`` decoded by cv2.imread into the image this thread decoded its previous frame into, None where
    it is not decoded there: a new image per frame (8 MB for ScanNet++) cost the decoding threads 5 ms of kernel time
    (page faults) per 8 ms decode.

    imread leaves its output as it was where it cannot decode a file, and decodes a truncated JPEG that imdecode
    rejects: its output is used only if it wrote the last pixel, and only for complete JPEGs (ending with EOI: the
    caller checks)."""
    image = getattr(_DECODED, "image", None)
    if image is None:
        return None
    image[-1, -1] = _UNWRITTEN
    try:
        decoded = cv2.imread(path, image, CV2_FLAGS)
    except cv2.error:  # another image size
        return None
    return image if decoded is image and not np.array_equal(image[-1, -1], _UNWRITTEN) else None


def _ends_with_eoi(path: str) -> bool:
    """Whether the file ``path`` ends with the JPEG end-of-image marker (False where it cannot be read)."""
    try:
        with open(path, "rb", buffering=0) as fh:
            fh.seek(-len(_EOI), os.SEEK_END)
            return fh.read(len(_EOI)) == _EOI
    except OSError:
        return False


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG header without decoding pixels; None if ``data`` is not a JPEG.

    Uses Pillow's JPEG plugin directly: Ultralytics patches ``PIL.Image.open`` to pip-install
    pi-heif whenever Pillow cannot identify an image.
    """
    from PIL import JpegImagePlugin

    try:
        with JpegImagePlugin.JpegImageFile(io.BytesIO(data)) as image:
            width, height = image.size
    except Exception:
        return None
    return (int(width), int(height)) if width > 0 and height > 0 else None


def _yoloe_keys(cfg: dict, models: Models, scene_id: str):
    """The YOLOE cache key of a frame of the scene, by (frame id, JPEG sha256, (width, height)); what the frames
    share (the model provenance among it) is prepared once."""
    key = key_factory("yoloe", cfg, scene_id=scene_id, input_decoder=CV2_DECODER,
                      model_id=Path(cfg["models"]["checkpoint"]).stem,
                      model_commit=models.yoloe.provenance["ultralytics_version"],
                      checkpoint_sha256=models.yoloe.checkpoint_sha, params=models.yoloe.provenance)
    return lambda fid, jpeg_sha256, size: key(frame_id=int(fid), input_sha256=jpeg_sha256, input_resolution=size)


def _calibrated(prediction: PackedPredictions, odds: np.ndarray | None) -> PackedPredictions:
    """``prediction`` with its class posteriors calibrated (models.class_calibration).

    The cache always holds the raw predictions; calibration is applied to a copy, on the streaming thread.
    """
    if odds is None or not len(prediction.class_scores):
        return prediction
    return PackedPredictions(prediction.frame_id, prediction.height, prediction.width, prediction.masks_packed,
                             prediction.scores, calibrate(prediction.class_scores, odds))


def _load_frame(path: str, fid: int, models: Models, cache: ArtifactCache | None, key_for=None, out=None):
    """(image size (h, w) or None, cache key or None, cached prediction or None, letterboxed image or None) of one
    frame: _read_frame's result, with the image letterboxed for YOLOE on this I/O thread (YoloE.letterbox, into
    pinned memory: ``out`` where given), so that neither holds up the thread that drives the GPU. The image itself is
    not returned: the thread decodes its next frame into it."""
    image, key, cached = _read_frame(path, fid, cache, key_for)
    if image is None:
        return None, key, cached, None
    return image.shape[:2], key, cached, models.yoloe.letterbox(image, out)


def _read_frame(path: str, fid: int, cache: ArtifactCache | None, key_for=None):
    """Return (bgr image or None, cache key or None, cached raw prediction or None) for one frame; ``key_for`` makes
    the frame's cache key (_yoloe_keys). The image is valid until this thread reads its next frame (_decode_file).

    The cache key holds the decoded image size; JPEG frames take it from their header, so cached
    frames are not decoded.
    """
    if cache is None and getattr(_DECODED, "image", None) is not None and _ends_with_eoi(path):
        # Decoded without reading the file here (only its last bytes are): reading it first (a new 0.3-1.5 MB bytes
        # object per frame) took 1.2-1.7 ms per frame with 16 I/O threads, ahead of every decode. Anything
        # _decode_file would not decode with imread takes the path below.
        image = _imread_into(path)
        if image is not None:
            return image, None, None
    try:
        data = Path(path).read_bytes()
    except OSError as exc:  # status.json records repr(exc), which for FileNotFoundError omits the path
        raise OSError(f"cannot read colour image {path}: {exc.strerror or exc}") from exc
    if cache is None:
        return _decode_file(data, path), None, None
    image, size = None, _jpeg_size(data)
    if size is None:
        image = _decode(data, path)
        size = (image.shape[1], image.shape[0])
    key = key_for(fid, sha256_bytes(data), size)
    cached = cache.get_yoloe(key)
    if cached is not None:
        return None, key, cached
    if image is None:
        image = _decode_file(data, path)
        if (image.shape[1], image.shape[0]) != size:
            raise OSError(f"{path}: decoded size {image.shape[1::-1]} differs from the JPEG header {size}")
    return image, key, None


# ------------------------------------------------------------------------------------ scene runs
@dataclass
class SceneRun:
    scene_id: str
    result: dict[str, Any]
    context_info: dict[str, Any]
    run_info: dict[str, Any]
    ledger: RunLedger

    @property
    def num_vertices(self) -> int:
        return int(self.result["num_vertices"])

    @property
    def num_leaves(self) -> int:
        return int(self.result["num_leaves"])


@dataclass
class PendingScene:
    """A scene whose predictions have all been streamed; ``finish`` completes it (GIL released)."""
    scene_id: str
    cfg: dict
    scene: Any
    ledger: RunLedger
    frame_ids: list[int]
    identity: Future | None
    cache_writes: list[Future]

    def finish(self) -> SceneRun:
        """Complete the scene; the C++ scene is released when this returns (and destroyed on a background thread) or
        raises (it is not reusable)."""
        try:
            run = self._finish()
        except BaseException as exc:
            # The identity check's and the cache writes' exceptions are held by their futures: keeping the
            # frames' locals would keep the failed scene alive in a reference cycle (future -> exception ->
            # traceback -> frame -> scene) until the garbage collector runs.
            traceback.clear_frames(exc.__traceback__)
            raise
        else:
            # Destroying a finished scene only frees its buffers (mesh, frame evidence; 0.2-2 ms): a background
            # thread does it by dropping the scene's only reference (the list's).
            scene, self.scene = [self.scene], None
            _pool("release", 1).submit(scene.clear)
            return run
        finally:
            self.scene, self.identity, self.cache_writes = None, None, []

    def _finish(self) -> SceneRun:
        # Check a Replica/ScanNet++ preparation against its mesh before running the C++ tail on it.
        identity = self.identity.result() if self.identity is not None else None
        result = self.scene.finish()
        calibration = top1_class_factors(self.cfg, result)
        if calibration is not None:  # a factor per class: the order of every class's masks is kept
            calibrate_outputs(result, *calibration)
        for future in self.cache_writes:
            future.result()
        self.ledger.stage_times.update({k: self.ledger.stage_times.get(k, 0.0) + v
                                        for k, v in self.scene.stage_times().items()})
        task = self.cfg["inference"]["task"]
        result["output_task"] = task
        if identity is not None and identity["num_vertices"] != result["num_vertices"]:
            raise ValueError(f"{self.scene_id}: mesh vertex count {result['num_vertices']} differs from its "
                             f"geometry signature ({identity['num_vertices']})")
        failures = [{"stage": "instances", "reason": "sai3d_all_zero_similarity", "sai3d_stage": int(st),
                     "threshold": float(self.cfg["instances"]["sai3d"]["thres_connect"][st]),
                     "scene_id": self.scene_id} for st in result["sai3d"]["failed_stages"]]
        self.ledger.failures.extend(failures)
        context_info = _context_info(result, self.frame_ids, identity)
        run_info = _run_info(result, self.cfg)
        self.ledger.node_counts.update(leaves=int(result["num_leaves"]))
        return SceneRun(self.scene_id, result, context_info, run_info, self.ledger)


def start_scene(scene_id: str, cfg: dict, models: Models, *, cache: ArtifactCache | None = None,
                ledger: RunLedger | None = None) -> PendingScene:
    """Create the C++ scene and stream every candidate frame's YOLOE prediction into it."""
    ledger = ledger if ledger is not None else RunLedger()
    ledger.cache_state = "empty" if cache is None else "replay"
    timer = StageTimer(ledger, sync_cuda=False)
    paths = cfg["paths"]
    vocabulary = cfg["data"]["vocabulary"]
    with timer("read_frames"):
        mesh_path = prepared_asset(paths["prepared_root"], scene_id, "mesh.ply")
        frameset = load_frameset(scene_id, paths["prepared_root"])
        identity = None
        if models.verify_inputs and vocabulary in ("replica51", "scannetpp100"):
            meta = json.loads((Path(paths["prepared_root"]) / scene_id / "meta.json").read_text())
            dataset = "replica" if vocabulary == "replica51" else "scannetpp_v2"
            # On its own thread: hashing a large mesh would hold up an I/O thread that the first frames need.
            identity = _pool("identity", 1).submit(_check_identity, mesh_path, meta, dataset, scene_id)
    # A stale preparation is reported by PendingScene.finish (when streaming succeeds).
    scene, cache_writes = _stream_scene(scene_id, cfg, models, cache, ledger, timer, mesh_path, frameset)
    return PendingScene(scene_id, cfg, scene, ledger, [int(f) for f in frameset.frame_ids], identity, cache_writes)


def _stream_scene(scene_id: str, cfg: dict, models: Models, cache: ArtifactCache | None, ledger: RunLedger,
                  timer: StageTimer, mesh_path: Path, frameset):
    """start_scene's checks of the prepared frames, the C++ scene, and the prediction stream."""
    num_frames = len(frameset.frame_ids)
    batch = int(cfg["models"]["batch"])
    # Per-class logit calibration of the class posteriors (models.class_calibration), after the cache.
    class_names = get_vocabulary(cfg["data"]["vocabulary"], cfg["data"]["custom_classes"])[1]
    odds = odds_factors(cfg, class_names, verify_table=models.verify_inputs)
    window = max(2 * batch, 8)
    pool = io_pool()
    key_for = _yoloe_keys(cfg, models, scene_id) if cache is not None else None
    futures: dict[int, Future] = {}
    submitted = 0
    cache_writes: list[Future] = []
    scene = staging = None
    # The frames are letterboxed into pinned buffers of whole batches (when the predictor knows their letterbox), so
    # that each batch goes to the GPU in one copy; a buffer is released with the last of its frames.
    chunk = batch * max(1, STAGING_FRAMES // batch)
    color_size = int(frameset.color_intrinsics.height), int(frameset.color_intrinsics.width)
    # add_prediction runs on one dedicated thread (so in frame order, calibrating each prediction first) and
    # overlaps the next batch.
    streamer = _pool("stream", 1)
    streaming: list[Future] = []

    def stream(items) -> None:
        for i, raw in items:
            p = _calibrated(raw, odds)
            scene.add_prediction(i, p.frame_id, p.height, p.width, p.masks_packed, p.scores, p.class_scores)

    def submit_until(stop: int) -> None:
        nonlocal submitted, staging
        while submitted < min(stop, num_frames):
            i = submitted
            if i % chunk == 0:
                staging = models.yoloe.staging(min(chunk, num_frames - i), *color_size)
            futures[i] = pool.submit(_load_frame, frameset.color_paths[i], int(frameset.frame_ids[i]), models,
                                     cache, key_for, None if staging is None else staging[i % chunk])
            submitted += 1

    def hand_over(indices: list[int], keys: list, predictions: list, todo: list[int], pending) -> None:
        """Collect a batch's YOLOE predictions, queue their cache writes and stream the batch into the scene."""
        if todo:
            with timer("yoloe"):
                try:
                    encoded = models.yoloe.collect(pending)
                except BaseException:  # the batch's other forward passes do not run on (YoloE.cancel)
                    models.yoloe.cancel(pending)
                    raise
                if len(encoded) != len(todo):
                    raise RuntimeError("YOLOE returned a different number of predictions than input frames")
            for j, prediction in zip(todo, encoded):
                if cache is not None:  # the cache holds raw predictions
                    cache_writes.append(pool.submit(cache.put_yoloe, keys[j], prediction))
                predictions[j] = prediction
        with timer("stream_predictions"):
            while streaming and streaming[0].done():  # raise a failed hand-over without delay
                streaming.pop(0).result()
            streaming.append(streamer.submit(stream, list(zip(indices, predictions))))

    in_flight, pending = [], None  # the batches submitted to YOLOE and not handed over yet; the last one submitted
    try:
        with timer("read_frames"):
            if not num_frames:
                raise ValueError(f"{scene_id}: no candidate frames")
            if models.verify_inputs:
                views = cfg["views"]
                budget, stride = views["max_candidate_frames"], views.get("frame_stride")
                if (frameset.max_candidate_frames, frameset.frame_stride) != (budget, stride):
                    raise ValueError(f"{scene_id}: prepared frame budget/stride "
                                     f"{(frameset.max_candidate_frames, frameset.frame_stride)} in "
                                     f"{cfg['paths']['prepared_root']} differs from configuration {(budget, stride)}")
                valid = frameset.num_frames_valid_pose
                expected_frames = (valid + stride - 1) // stride if stride is not None else min(budget, valid)
                if num_frames != expected_frames:
                    raise ValueError(f"{scene_id}: expected {expected_frames} prepared frames, got {num_frames}")
            submit_until(window)  # the first frames load while the scene is made
            frames = {
                "frame_ids": np.asarray(frameset.frame_ids, np.int64),
                "poses": np.asarray(frameset.poses, np.float64),
                "color_K": np.asarray(frameset.color_intrinsics.K, np.float64),
                "color_width": int(frameset.color_intrinsics.width),
                "color_height": int(frameset.color_intrinsics.height),
                "depth_K": np.asarray(frameset.depth_intrinsics.K, np.float64),
                "depth_width": int(frameset.depth_intrinsics.width),
                "depth_height": int(frameset.depth_intrinsics.height),
                "depth_paths": [str(p) for p in frameset.depth_paths],
                "depth_shift": float(frameset.depth_shift),
            }
            scene = _core.scene.Scene(scene_config(cfg, scene_id, models) | {"stage_timing": ledger.stage_timing,
                                                                             "diagnostics": DIAGNOSTICS},
                                      str(mesh_path), frames)
        # One batch in flight: a batch's forward pass is submitted before the previous batch is collected, so that
        # the GPU runs it while the host postprocesses and streams the previous one. CPU inference streams run the
        # passes of several batches concurrently: more earlier batches stay in flight (YoloE.in_flight).
        ahead = models.yoloe.in_flight
        for start in range(0, num_frames, batch):
            indices = list(range(start, min(start + batch, num_frames)))
            with timer("read_rgb"):
                loaded = [futures.pop(i).result() for i in indices]
            predictions: list[PackedPredictions | None] = [item[2] for item in loaded]
            todo = [j for j, prediction in enumerate(predictions) if prediction is None]
            pending = None
            if todo:
                with timer("yoloe"):
                    pending = models.yoloe.submit([loaded[j][0] for j in todo], [loaded[j][3] for j in todo],
                                                  [int(frameset.frame_ids[indices[j]]) for j in todo])
                    ledger.add_calls("yoloe_images", len(todo))
            submit_until(start + batch + window)  # after the batch's forward pass: the I/O pool has frames queued
            while in_flight and (len(in_flight) >= ahead or pending is None):
                hand_over(*in_flight.pop(0))
            current = indices, [item[1] for item in loaded], predictions, todo, pending
            del loaded
            if pending is None:  # every frame cached: nothing to wait for
                hand_over(*current)
            else:
                in_flight.append(current)
        while in_flight:
            hand_over(*in_flight.pop(0))
        with timer("stream_wait"):
            while streaming:
                streaming.pop(0).result()
    except BaseException:
        for future in [*futures.values(), *streaming]:
            future.cancel()
        # The forward passes in flight (CPU inference streams) do not run on into the next scene's.
        for runs in [*(item[4] for item in in_flight), pending]:
            if runs is not None:
                models.yoloe.cancel(runs)
        wait(streaming)  # a hand-over in progress ends before the scene is released
        raise
    return scene, cache_writes


@functools.lru_cache(maxsize=None)
def _mesh_identity(path: str, size: int, mtime_ns: int) -> tuple[str, int]:
    identity = geometry_identity(path)
    return identity["sha256"], identity["num_vertices"]


def _check_identity(mesh_path: Path, meta: dict, dataset: str, scene_id: str) -> dict:
    """The mesh's geometry_identity, checked against its preparation; hashed once per run and mesh file."""
    path = Path(mesh_path).resolve()
    stat = path.stat()
    sha256, num_vertices = _mesh_identity(str(path), stat.st_size, stat.st_mtime_ns)
    if meta.get("dataset") != dataset or meta.get("mesh_sha256") != sha256:
        raise ValueError(f"{scene_id}: prepared {dataset} frames do not match the source mesh; re-prepare")
    return {"sha256": sha256, "num_vertices": num_vertices}


def run_scene(scene_id: str, cfg: dict, models: Models, *, cache: ArtifactCache | None = None,
              ledger: RunLedger | None = None) -> SceneRun:
    return start_scene(scene_id, cfg, models, cache=cache, ledger=ledger).finish()


def run_scene_uncached(scene_id: str, cfg: dict, models: Models, *,
                       stage_timing: bool = True) -> tuple[SceneRun, RunLedger]:
    """One timed, uncached scene run (benchmark): wall time from start to finished outputs in memory."""
    ledger = RunLedger(stage_timing=stage_timing)
    cuda_sync()
    t0 = time.perf_counter()
    run = run_scene(scene_id, cfg, models, cache=None, ledger=ledger)
    cuda_sync()
    ledger.wall_time = time.perf_counter() - t0
    return run, ledger


def _context_info(r: dict, frame_ids: list[int], identity: dict | None) -> dict:
    """Scene context of scene_info.json. Every candidate frame is a view; the per-view lists are in frame order."""
    info = {
        "num_vertices": int(r["num_vertices"]), "num_faces": int(r["num_faces"]), "num_edges": int(r["num_edges"]),
        "num_leaves": int(r["num_leaves"]), "num_candidate_frames": len(frame_ids),
        "frame_ids": frame_ids,
        "masks_per_view": [int(x) for x in r["masks_per_view"]],
        "mask_pixel_coverage": [float(x) for x in r["mask_pixel_coverage"]],
        "visible_vertices_per_view": [int(x) for x in r["visible_vertices_per_view"]],
        "observed_vertex_fraction": float(r["observed_vertex_fraction"]),
        "semantic_views": int(r["semantic_views"]),
        "semantic_observed_vertex_fraction": float(r["semantic_observed_vertex_fraction"]),
    }
    if identity is not None:
        info["geometry"] = identity
        info["triangulation"] = "fan_preserve_vertex_order"
    return info


def _run_info(r: dict, cfg: dict) -> dict:
    ccfg = cfg["instances"]["consensus"]
    labels = np.asarray(r["labels"])
    sai = r["sai3d"]
    task = cfg["inference"]["task"]
    semantic_output = task in ("all", "semantic")
    top1_output = task in ("all", "instance-top1")
    hypothesis_limit = 300 if task == "instance-top300" else GLOBAL_HYPOTHESIS_LIMIT
    instance_protocol = None if task == "semantic" else {
        "main": "top1" if top1_output else task.removeprefix("instance-"),
        "additional": ["top300", "top600"] if task == "all" else [],
        "hypothesis_selection": "global_topk" if task != "instance-top1" else None,
        "hypothesis_limit": hypothesis_limit if task != "instance-top1" else None,
        "candidate_pool": "all_positive_classes_after_quality_and_class_nms" if task != "instance-top1"
                          else "one_class_per_mask_after_quality_and_class_nms",
        "tie_break": "mask_index_then_class_id", "confidence": "ranked",
    }
    if (instance_protocol is not None and cfg["data"]["vocabulary"] == "scannetpp100"
            and cfg["data"]["custom_classes"] is None):
        instance_protocol["num_classes"] = cfg["data"]["scannetpp_instance_classes"]
    return {
        "vocabulary": "custom" if cfg["data"]["custom_classes"] is not None else cfg["data"]["vocabulary"],
        **({"custom_classes": cfg["data"]["custom_classes"], "base_vocabulary": cfg["data"]["vocabulary"],
            "class_ids": list(range(len(cfg["data"]["custom_classes"])))}
           if cfg["data"]["custom_classes"] is not None else {}),
        "inference_task": task,
        "num_leaves": int(r["num_leaves"]), "num_instances": int(len(r["regions"])),
        "final_instance_count": int(r["num_instances"]),
        "invalid_instances": int((labels < 0).sum()) if top1_output else None,
        "num_hypotheses": int(len(r["hyp_label"])),
        "num_class_hypotheses": int(r["num_class_hypotheses"]),
        "instance_prediction_protocol": instance_protocol,
        "abstain_vertex_fraction": (np.count_nonzero(np.asarray(r["sem_labels"]) < 0) / len(r["sem_labels"])
                                    if semantic_output else None),
        "partition_check": r["partition_check"],
        "semantics": {"semantic_views": int(r["semantic_views"]),
                      "valid_instances": int((labels >= 0).sum()) if top1_output else None},
        "backend": {"stage_diagnostics": sai["stage_diagnostics"],
                    "leaves_never_observed": sai["leaves_never_observed"],
                    "direct_pairs_never_coobserved": sai["direct_pairs_never_coobserved"],
                    "provenance": {"backend": "sai3d", "upstream_commit": SAI3D_UPSTREAM_COMMIT,
                                   "merge_scope": "neighbors", "visibility": "sai3d", "adjacency_graph": "knn8",
                                   "leaf_order": "partition", "num_views": int(sai["num_views"]),
                                   "device": "cpu"}},
        "completion": {"enabled": bool(ccfg["complete_unobserved"]),
                       "attached_leaves": int(r["num_attached_leaves"])},
        "consensus": {"enabled": bool(ccfg["enabled"]), "refine": ccfg["refine"],
                      "hierarchy": bool(ccfg["hierarchy"]), "hierarchy_seeds": int(r["num_hierarchy"]),
                      "first_tier_proposals": int(r["num_first_tier"]),
                      "lift": bool(ccfg["lift"]), "lifted_proposals": int(r["num_lifted"]),
                      "algorithm": "support_mesh_gate_v1", "adjacency": "mesh"},
    }


# --------------------------------------------------------------------------------------- outputs
def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f"<array {x.shape} {x.dtype}>"
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def ledger_dict(ledger: RunLedger) -> dict:
    return _jsonable({
        "wall_time": ledger.wall_time, "stage_times": ledger.stage_times, "cache_state": ledger.cache_state,
        "model_calls": ledger.model_calls, "node_counts": ledger.node_counts,
    })


def write_scene_outputs(out_dir: Path, run: SceneRun, ledger: RunLedger | None = None) -> None:
    """Write predictions in the format read by ``evaluate``."""
    ledger = ledger if ledger is not None else run.ledger
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r = run.result
    task = read_output_task(r, out_dir)
    if task != run.run_info["inference_task"]:
        raise ValueError(f"{out_dir}: result output_task differs from run inference_task")
    semantic_output = task in ("all", "semantic")
    instance_output = task != "semantic"
    custom_classes = run.run_info.get("custom_classes")
    vocabulary_arrays = ({"vocabulary": "custom", "class_names": np.asarray(custom_classes, dtype=str),
                          "class_ids": np.arange(len(custom_classes), dtype=np.int64)}
                         if custom_classes is not None else {})
    info_path = out_dir / "scene_info.json"
    if info_path.is_file():
        previous_run = json.loads(info_path.read_text())["run"]
        if "inference_task" not in previous_run:
            raise ValueError(f"{info_path}: missing required run.inference_task")
        previous_task = previous_run["inference_task"]
        if previous_task != task:
            raise ValueError(f"{out_dir}: existing predictions use inference.task={previous_task}; "
                             f"use a new output directory for inference.task={task}")
        if previous_run.get("custom_classes") != custom_classes:
            raise ValueError(f"{out_dir}: existing predictions use a different vocabulary; use a new output directory")
    # An interrupted export may have prediction archives but no scene_info yet. Check each
    # archive's task before overwriting any predictions.
    for previous_path in (out_dir / "semantic_predictions.npz", out_dir / "instance_predictions" / "instances.npz"):
        if previous_path.is_file():
            with np.load(previous_path) as previous:
                previous_task = read_output_task(previous, previous_path)
            if previous_task != task:
                raise ValueError(f"{previous_path}: existing predictions use inference.task={previous_task}; "
                                 f"use a new output directory for inference.task={task}")
    n, num_leaves = run.num_vertices, run.num_leaves
    p2l = np.asarray(r["point_to_leaf"], np.int32)
    if (semantic_output and r["sem_labels"].shape != (n,)) or p2l.shape != (n,):
        raise AssertionError("per-vertex outputs do not cover the mesh")
    if semantic_output:
        semantic_arrays = {
            **vocabulary_arrays,
            "output_task": task,
            "labels": np.asarray(r["sem_labels"], np.int32),
            "scores": np.asarray(r["sem_scores"], np.float32).astype(np.float16),
            "observed": np.asarray(r["observed"], bool),
            "source_level": np.asarray(r["sem_source_level"], np.int8),
        }
        savez_compressed(out_dir / "semantic_predictions.npz", semantic_arrays)
    savez_compressed(out_dir / "partition.npz", {"point_to_leaf": p2l, "num_leaves": num_leaves})
    if instance_output:
        (out_dir / "instance_predictions").mkdir(exist_ok=True)
        labels = np.asarray(r["labels"], np.int64)
        limit = 300 if task == "instance-top300" else 0 if task == "instance-top1" else GLOBAL_HYPOTHESIS_LIMIT
        instance_arrays = {
            **vocabulary_arrays,
            "output_task": task,
            # Spatial mask r: the vertices of the partition leaves region_leaves[region_indptr[r]:region_indptr[r + 1]].
            "mask_format": MASK_FORMAT, "region_indptr": np.asarray(r["regions"].indptr, np.int64),
            "region_leaves": np.asarray(r["regions"].leaves, np.int32),
            "num_vertices": n, "labels": labels, "scores": np.asarray(r["scores"], np.float32),
            "final_instance_count": int(r["num_instances"]),
            # [num_leaves] the final instance owning each leaf exclusively (partition.npz maps vertices to leaves).
            "final_instance_owner": np.asarray(r["instance_owner"], np.int32),
            "hyp_instance": np.asarray(r["hyp_instance"], np.int64),
            "hyp_label": np.asarray(r["hyp_label"], np.int64),
            "hyp_score": np.asarray(r["hyp_score"], np.float32),
            "hypothesis_limit": limit,
            "hypothesis_selection": "global_topk" if limit else "none",
        }
        if "pre_nms_scores" in r:
            vocabulary = run.run_info.get("base_vocabulary", run.run_info["vocabulary"])
            class_ids, _ = get_vocabulary(vocabulary, custom_classes)
            instance_arrays.update(
                class_ids=np.asarray(class_ids, np.int64), num_first_tier=int(r["num_first_tier"]),
                num_lifted=int(r["num_lifted"]), pre_nms_scores=r["pre_nms_scores"],
                ranking_class_scores=r["ranking_class_scores"], dedup_indices=r["dedup_indices"],
                dedup_labels=r["dedup_labels"], dedup_scores=r["dedup_scores"])
        savez_compressed(out_dir / "instance_predictions" / "instances.npz", instance_arrays)
    if "diagnostics" in r:
        dg = dict(r["diagnostics"])
        observed = dg.pop("observed_regions")
        np.savez(out_dir / "diagnostics.npz", regions_indptr=r["regions"].indptr, regions_leaves=r["regions"].leaves,
                 observed_indptr=observed.indptr, observed_leaves=observed.leaves,
                 num_instances=int(r["num_instances"]), num_first_tier=int(r["num_first_tier"]),
                 num_lifted=int(r["num_lifted"]), **{k: np.asarray(v) for k, v in dg.items()})
    (out_dir / "timing.json").write_text(json.dumps({"scene": ledger_dict(ledger)}, indent=1))
    (out_dir / "failures.json").write_text(json.dumps(_jsonable(ledger.failures), indent=1))
    (out_dir / "scene_info.json").write_text(json.dumps(_jsonable({"context": run.context_info,
                                                                    "run": run.run_info}), indent=1))


def configuration_header(run_dir: Path, cfg: dict, scenes: list[str], extra: dict | None = None) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    save_resolved(cfg, run_dir / "resolved_config.yaml")
    (run_dir / "split_manifest.csv").write_text("scan_id\n" + "\n".join(scenes) + "\n")
    meta = {"config_hash": config_hash(cfg), **(extra or {})}
    (run_dir / "run_meta.json").write_text(json.dumps(_jsonable(meta), indent=1))


def set_cpu_threads(threads: int) -> int:
    """Size the C++ thread pool (``threads`` <= 0: one thread per available physical core, cpu_workers); returns
    the size.

    Call it before the first scene: the I/O pool takes its size from the C++ pool when it is created.
    """
    resolved = cpu_workers() if threads <= 0 else int(threads)
    _core.set_num_threads(resolved)
    return resolved
