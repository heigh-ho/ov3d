from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs/base.yaml"
DATASETS = ("scannet200", "replica", "scannetpp_v2")
FRAME_BUDGET = 64
MODEL_CHECKPOINT = "yoloe-26l-seg.pt"
INFERENCE_TASKS = ("all", "semantic", "instance-top1", "instance-top300", "instance-top600")
CPU_PRECISIONS = ("float32", "bfloat16")  # models.cpu_precision: YOLOE's precision on CPU (CUDA: float16)
CPU_KERNELS = ("native", "torch")  # models.cpu_kernels: YOLOE's head and float32 3x3 convolutions on CPU
_DATASET_SCHEMA = {
    "paths": dict.fromkeys(("raw_root", "label_tsv", "prepared_root")),
    "data": dict.fromkeys(("vocabulary", "split_file", "mesh_suffix")),
}
_CONFIG_SCHEMA = {
    "inference": {"task": None, "extent_validation": None},
    "paths": dict.fromkeys(("raw_root", "label_tsv", "prepared_root", "cache_root", "checkpoints")),
    "data": dict.fromkeys(("vocabulary", "split_file", "mesh_suffix", "custom_classes", "scannetpp_instance_classes")),
    "views": dict.fromkeys(("max_candidate_frames", "frame_stride", "depth_tolerance_m", "mask_depth_gate_m", "owner_area_power")),
    "models": dict.fromkeys(("device", "checkpoint", "imgsz", "batch", "confidence", "max_det",
                             "prompts", "posterior_heads", "mask_logit", "class_calibration",
                             "class_calibration_lambda", "class_calibration_table", "cpu_precision",
                             "cpu_kernels")),
    "geometry": dict.fromkeys(("segmentator_kthresh", "segmentator_min_verts")),
    "instances": {"sai3d": dict.fromkeys(("thres_connect", "max_neighbor_distance",
                                          "knn_k", "depth_rtol", "geom_cc")),
                  "consensus": dict.fromkeys(("enabled", "refine", "preserve_expanded_seeds",
                                              "preserve_expanded_lifts_max_iou", "match_iou", "theta",
                                              "smooth_angle_deg", "hierarchy", "lift",
                                              "lift_min_cover", "lift_weight", "complete_unobserved"))},
    "layout": dict.fromkeys(("enabled", "confidence", "angle_deg", "floor_tol_m",
                             "ceiling_tol_m", "wall_min_height_m", "unobserved_fallback")),
    "semantics": dict.fromkeys(("iou_weight", "iou_mass_power", "power_mean", "view_share_power",
                                "quality_shrink",
                                "visible_ref", "class_nms", "rank_weight", "class_conc_power",
                                "presence_conc_power", "size_strength", "size_dof",
                                "room_context", "context_beta", "nms_sigma", "nms_contain_alpha",
                                "mask_quality", "object_context", "object_context_sigma",
                                "object_context_tau", "context_score",
                                "lift_labels", "pool_strength", "pool_sigma",
                                "pool_kappa", "top1_size_ref", "top1_size_power", "subordinate_prior",
                                "leaf_evidence", "neighbor_strength", "complete_unobserved", "class_presence",
                                "semantic_agreement", "sem_agree_floor", "top1_joint_nms", "lift_rank_weight",
                                "top1_calibration_table", "top1_cal_range_power", "top1_cal_count_power",
                                "top1_cal_scale_power")),
}


def device_cache_root(cfg: dict, device: str) -> Path:
    """Root for predictions and prompt embeddings shared by devices of the same type."""
    return Path(cfg["paths"]["cache_root"]) / device.partition(":")[0]


def cpu_yoloe_params(native_kernels: bool, precision: str = "float32") -> dict[str, str | None]:
    """What YOLOE's provenance, part of its cache key, records of CPU predictions only (None: not recorded)."""
    kernels = ("winograd_f4x4_3x3,projected_head_at_detections" if precision == "float32"
               else "projected_prompt_scores")
    return {"mask_decode": "box_restricted",
            "cpu_kernels": kernels if native_kernels else None}


def expected_prediction_file(cfg: dict) -> str:
    """Scene-relative prediction archive identifying a completed output task."""
    task = cfg["inference"]["task"]
    return "semantic_predictions.npz" if task in ("all", "semantic") else "instance_predictions/instances.npz"


def apply_overrides(cfg: dict, overrides: list[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, separator, raw = item.partition("=")
        if not separator:
            raise ValueError(f"override must be key=value: {item!r}")
        key = key.strip()
        node = cfg
        parts = key.strip().split(".")
        for part in parts[:-1]:
            if not isinstance(node, dict) or part not in node:
                raise ValueError(f"unknown configuration entry: {key!r}")
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise ValueError(f"unknown configuration entry: {key!r}")
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


def _resolve_dataset(cfg: dict, dataset: str | None) -> dict:
    """Expand a shared configuration; saved single-dataset configurations are already resolved."""
    if "datasets" not in cfg:
        if dataset is not None:
            raise ValueError("dataset selection requires a configuration with datasets; "
                             "resolved configurations already select a dataset")
        return copy.deepcopy(cfg)
    selected = dataset if dataset is not None else cfg.get("dataset")
    if not isinstance(selected, str) or selected not in DATASETS:
        raise ValueError(f"dataset must be one of {DATASETS}, got {selected!r}")
    _validate_keys(cfg["datasets"], {name: _DATASET_SCHEMA for name in DATASETS}, "datasets.")
    resolved = copy.deepcopy({key: value for key, value in cfg.items() if key not in ("dataset", "datasets")})
    for section, values in cfg["datasets"][selected].items():
        if not isinstance(resolved.get(section), dict):
            raise ValueError(f"configuration entry must be a mapping: {section}")
        resolved[section].update(copy.deepcopy(values))
    return resolved


def load_config(path: str | Path = "configs/base.yaml", overrides: list[str] | None = None,
                *, dataset: str | None = None) -> dict:
    """Load a dataset profile, then apply overrides and validate the expanded configuration."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    with path.open() as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    cfg = _resolve_dataset(cfg, dataset)
    if isinstance(cfg.get("data"), dict):
        cfg["data"].setdefault("scannetpp_instance_classes", 84)
    # Resolved configurations from earlier runs predate the optional score export.
    if isinstance(cfg.get("inference"), dict):
        cfg["inference"].setdefault("extent_validation", False)
    if isinstance(cfg.get("views"), dict):
        cfg["views"].setdefault("frame_stride", None)
    if isinstance(cfg.get("models"), dict):  # earlier runs ran YOLOE in float32 with PyTorch's kernels on CPU
        cfg["models"].setdefault("cpu_precision", "float32")
        cfg["models"].setdefault("cpu_kernels", "torch")
    if isinstance(cfg.get("semantics"), dict):
        cfg["semantics"].setdefault("iou_mass_power", None)
        for key, value in (("top1_calibration_table", None), ("top1_cal_range_power", 0.5),
                           ("top1_cal_count_power", 1.0), ("top1_cal_scale_power", 0.5)):
            cfg["semantics"].setdefault(key, value)
    cfg = apply_overrides(cfg, overrides)
    _validate_keys(cfg, _CONFIG_SCHEMA)
    instance_classes = cfg["data"]["scannetpp_instance_classes"]
    if type(instance_classes) is not int or instance_classes not in (84, 100):
        raise ValueError("data.scannetpp_instance_classes must be 84 or 100")
    if instance_classes == 100 and (cfg["data"]["vocabulary"] != "scannetpp100"
                                    or cfg["data"]["custom_classes"] is not None):
        raise ValueError("100 instance classes require scannetpp_v2 without custom classes")
    if cfg["data"]["custom_classes"] is not None:
        from .data.labels import validate_custom_classes

        cfg["data"]["custom_classes"] = validate_custom_classes(cfg["data"]["custom_classes"])
        # Free-text queries have no benchmark calibration, class priors or class restrictions.
        cfg["models"].update(prompts="names", class_calibration="none", class_calibration_lambda=0.0,
                             class_calibration_table=None)
        cfg["layout"]["enabled"] = False
        cfg["semantics"].update(size_strength=0.0, room_context=False, object_context=0.0,
                                context_score=False,
                                pool_strength=0.0, top1_size_power=0.0, subordinate_prior=1.0, class_presence=0.0,
                                top1_calibration_table=None)
    elif cfg["data"]["vocabulary"] == "scannet20" and cfg["semantics"]["top1_calibration_table"] == "builtin":
        # The three packaged validation tables use ScanNet200, Replica51 and ScanNet++100.
        cfg["semantics"]["top1_calibration_table"] = None
    if cfg["inference"]["task"] not in INFERENCE_TASKS:
        raise ValueError(f"inference.task must be one of {INFERENCE_TASKS}")
    extent_validation = cfg["inference"]["extent_validation"]
    if type(extent_validation) is not bool:
        raise ValueError("inference.extent_validation must be a boolean")
    if extent_validation and (cfg["inference"]["task"] not in ("all", "instance-top1")
                              or cfg["data"]["custom_classes"] is not None
                              or not cfg["semantics"]["class_nms"] or cfg["semantics"]["top1_joint_nms"] is not True):
        raise ValueError("extent validation requires benchmark classes, all or instance-top1 outputs, "
                         "semantics.class_nms and semantics.top1_joint_nms")
    if cfg["models"]["posterior_heads"] not in ("one2one", "mean"):
        raise ValueError("models.posterior_heads must be one2one or mean")
    if cfg["models"]["cpu_precision"] not in CPU_PRECISIONS:
        raise ValueError(f"models.cpu_precision must be one of {CPU_PRECISIONS}")
    if cfg["models"]["cpu_kernels"] not in CPU_KERNELS:
        raise ValueError(f"models.cpu_kernels must be one of {CPU_KERNELS}")
    from .data.prompts import PROMPT_MODES

    if cfg["models"]["prompts"] not in PROMPT_MODES:
        raise ValueError(f"models.prompts must be one of {PROMPT_MODES}")
    if type(cfg["layout"]["unobserved_fallback"]) is not bool:
        raise ValueError("layout.unobserved_fallback must be a boolean")
    _validate_sai3d(cfg["instances"]["sai3d"])
    _validate_consensus(cfg["instances"]["consensus"])
    _validate_depth_gate(cfg["views"])
    _validate_semantics(cfg["semantics"])
    _validate_combinations(cfg)
    from .data.labels import get_vocabulary
    from .models.calibration import validate as validate_calibration
    from .top1_calibration import validate as validate_top1_calibration

    get_vocabulary(cfg["data"]["vocabulary"], cfg["data"]["custom_classes"])
    validate_calibration(cfg)
    validate_top1_calibration(cfg)
    if not isinstance(cfg.get("_meta", {}), dict):
        raise ValueError("configuration entry must be a mapping: _meta")
    if cfg["models"]["checkpoint"] != MODEL_CHECKPOINT:
        raise ValueError(f"models.checkpoint must be {MODEL_CHECKPOINT}")
    validate_frame_selection(cfg["views"]["max_candidate_frames"], cfg["views"]["frame_stride"])
    cfg.setdefault("_meta", {})["config_path"] = str(path)
    return cfg


def validate_frame_selection(frames: int | None, stride: int | None) -> None:
    if (frames is None) == (stride is None):
        raise ValueError("set exactly one of views.max_candidate_frames and views.frame_stride")
    value = stride if frames is None else frames
    if type(value) is not int or value < 1:
        raise ValueError("the frame budget or stride must be a positive integer")


def _validate_sai3d(cfg: dict) -> None:
    if type(cfg["geom_cc"]) is not bool:
        raise ValueError("instances.sai3d.geom_cc must be a boolean")


def _validate_consensus(cfg: dict) -> None:
    prefix = "instances.consensus."
    for key in ("enabled", "refine", "preserve_expanded_seeds", "hierarchy", "lift", "complete_unobserved"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{prefix}{key} must be a boolean")
    # lift_weight: the second-tier (lifted) proposals' labelling weight, and their ranking weight when
    # semantics.lift_rank_weight is null.
    for key, upper in (("match_iou", 1.0), ("theta", 1.0), ("smooth_angle_deg", 180.0), ("lift_weight", 1.0),
                       ("preserve_expanded_lifts_max_iou", 1.0)):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= upper:
            raise ValueError(f"{prefix}{key} must be a finite number in [0, {upper:g}]")
    cover = cfg["lift_min_cover"]
    if type(cover) not in (int, float) or not math.isfinite(cover) or not 0 < cover <= 1:
        raise ValueError(f"{prefix}lift_min_cover must be a finite number in (0, 1]")


def _validate_depth_gate(cfg: dict) -> None:
    """Per-mask depth gate of the frame evidence (cpp/include/ov3d/frame.hpp FrameParams depth_gate_m).

    mask_depth_gate_m: margin (m) around a mask's depth range, the 5th-95th percentile of the camera depths of the
    visible vertices on its interior pixels (all 4 cardinal neighbours in the mask); a vertex outside the range of a
    covering mask cannot be its SAI3D pixel owner (the correspondences keep every covering mask). 0 = off.
    """
    exponent = cfg["owner_area_power"]
    if type(exponent) not in (int, float) or not math.isfinite(exponent) or exponent < 0:
        raise ValueError("views.owner_area_power must be a finite non-negative number")
    gate = cfg["mask_depth_gate_m"]
    if type(gate) not in (int, float) or not math.isfinite(gate) or gate < 0:
        raise ValueError("views.mask_depth_gate_m must be a finite non-negative number (metres)")


def _validate_semantics(cfg: dict) -> None:
    """Types and ranges of the scene-reasoning entries (object context and labelling)."""
    prefix = "semantics."
    if type(cfg["iou_weight"]) is not bool and cfg["iou_weight"] != "linear":
        raise ValueError("semantics.iou_weight must be true, linear or false")
    mass_power = cfg["iou_mass_power"]
    if mass_power is not None and (type(mass_power) is not int or mass_power not in (0, 1, 2)):
        raise ValueError("semantics.iou_mass_power must be null, 0, 1 or 2")
    if type(cfg["top1_joint_nms"]) is not bool and cfg["top1_joint_nms"] != "independent":
        raise ValueError("semantics.top1_joint_nms must be true, false or independent")
    for key in ("power_mean", "quality_shrink", "rank_weight", "room_context",
                "class_nms", "lift_labels", "mask_quality",
                "semantic_agreement", "leaf_evidence", "complete_unobserved", "context_score"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{prefix}{key} must be a boolean")
    pconc = cfg["presence_conc_power"]
    if pconc is not None and (type(pconc) not in (int, float) or not math.isfinite(pconc) or pconc < 0):
        raise ValueError(f"{prefix}presence_conc_power must be null or a finite non-negative number")
    # Multi-view reliability and ranking factors (cpp/include/ov3d/consensus.hpp region_evidence, scene.hpp):
    for key, upper in (("view_share_power", None),
                       ("class_conc_power", None),
                       ("nms_contain_alpha", 1.0),
                       ("sem_agree_floor", 1.0)):
        value = cfg[key]
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                or (upper is not None and value > upper)):
            raise ValueError(f"{prefix}{key} must be a finite number >= 0" + (f" and <= {upper:g}" if upper else ""))
    # Class presence verification of the semantic labels (pipeline.py class_ambiguity, cpp/include/ov3d/scene.hpp):
    # a class is labelled in a scene only when one of its regions scores (pre-NMS) at least class_presence times the
    # vocabulary's ambiguity times the scene's best region (0: off).
    value = cfg["class_presence"]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 1:
        raise ValueError(f"{prefix}class_presence must be a finite number in [0, 1)")
    # A decision prior from the class names (data/hierarchy.py): subordinate classes' evidence is scaled by
    # subordinate_prior (1: off).
    rho = cfg["subordinate_prior"]
    if type(rho) not in (int, float) or not math.isfinite(rho) or not 0 < rho <= 1:
        raise ValueError(f"{prefix}subordinate_prior must be a finite number in (0, 1]")
    for key in ("object_context", "object_context_tau"):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{prefix}{key} must be a finite non-negative number")
    sigma = cfg["object_context_sigma"]
    if type(sigma) not in (int, float) or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"{prefix}object_context_sigma must be a finite positive number (metres)")
    for key, positive in (("nms_sigma", True),
                          ("pool_strength", False), ("pool_sigma", True), ("pool_kappa", False),
                          ("top1_size_ref", True), ("top1_size_power", False),
                          ("neighbor_strength", False)):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"{prefix}{key} must be a finite {'positive' if positive else 'non-negative'} number")
    # The lifted proposals' ranking weight in the Top-1 output and in the all-class hypotheses (null: it falls back
    # on instances.consensus.lift_weight, which always weighs the labelling).
    value = cfg["lift_rank_weight"]
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f"{prefix}lift_rank_weight must be null or a finite number in [0, 1]")


def _validate_combinations(cfg: dict) -> None:
    """Settings that only take effect together with others: reject the combinations that would silently do
    nothing or mix score scales."""
    sem = cfg["semantics"]
    if sem["pool_strength"] > 0 and not sem["object_context"] > 0:
        raise ValueError("semantics.pool_strength > 0 needs the object context (semantics.object_context > 0)")
    if cfg["instances"]["consensus"]["complete_unobserved"] and not cfg["instances"]["consensus"]["enabled"]:
        # Completion extends the consensus proposals (cpp/src/scene/scene.cpp).
        raise ValueError("instances.consensus.complete_unobserved needs instances.consensus.enabled")


def _validate_keys(cfg: dict, schema: dict, prefix: str = "") -> None:
    if not isinstance(cfg, dict):
        raise ValueError(f"configuration entry must be a mapping: {prefix.rstrip('.')}")
    for key in cfg:
        if not prefix and key == "_meta":
            continue
        if key not in schema:
            raise ValueError(f"unknown configuration entry: {prefix}{key}")
    for key, value in schema.items():
        if key not in cfg:
            raise ValueError(f"missing configuration entry: {prefix}{key}")
        if isinstance(value, dict):
            _validate_keys(cfg[key], value, f"{prefix}{key}.")


def config_hash(cfg: dict, exclude: tuple[str, ...] = ("paths", "_meta")) -> str:
    payload = {key: value for key, value in cfg.items() if key not in exclude}
    # Keep existing uniform-run hashes (including saved ablation manifests) valid.
    if "data" in payload and payload["data"].get("scannetpp_instance_classes") == 84:
        payload["data"] = {k: v for k, v in payload["data"].items() if k != "scannetpp_instance_classes"}
    if "views" in payload and payload["views"].get("frame_stride") is None:
        payload["views"] = {key: value for key, value in payload["views"].items() if key != "frame_stride"}
    if "semantics" in payload and payload["semantics"].get("iou_mass_power") is None:
        payload["semantics"] = {key: value for key, value in payload["semantics"].items() if key != "iou_mass_power"}
    if "models" in payload:
        # Nor did earlier runs have these two. The kernels' predictions differ by float32 rounding only, and which of
        # them ran depends on the machine too (run_meta.json and the prediction cache key record it).
        dropped = {"cpu_kernels"} | ({"cpu_precision"} if payload["models"].get("cpu_precision") == "float32" else set())
        payload["models"] = {key: value for key, value in payload["models"].items() if key not in dropped}
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def save_resolved(cfg: dict, path: str | Path) -> None:
    out = copy.deepcopy(cfg)
    out.setdefault("_meta", {})["config_hash"] = config_hash(cfg)
    with open(path, "w") as stream:
        yaml.safe_dump(out, stream, sort_keys=False)


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
