"""Class calibration of the Top-1 scores (``semantics.top1_calibration_table``; null: off).

A Top-1 score ranks a mask among the masks of its class. Scores of different classes are not on one scale: a vague
class ("furniture", "container") or one the detector names everywhere collects high scores on objects of other
classes. Whenever predictions of different classes are compared (class-agnostic NMS, a prediction budget per
scene), such a class takes the place of the correct label. The calibration multiplies every Top-1 score by a factor
of its class,

    factor_c = (W_c ** range_power * n_c ** count_power * m_c ** scale_power) ** -1   (scaled to a maximum of 1),

with no annotation involved:

W_c  width of the class's commonsense size ranges (data/size_priors.py): the product of the four standard deviations
     of the size likelihood (cpp/src/semantics/size.cpp). A vague class has wide ranges. No data.
n_c  number of Top-1 masks labelled c in a collection of unlabelled scenes, plus 0.1 per scene.
m_c  mean of the ``top_k`` highest Top-1 scores of class c in that collection: the scale of the class's scores.

Top-1 scores are raw by default. For cross-class ranking, opt in with ``builtin`` to use the packaged
validation table, ``transductive`` to fit the current run, or a JSON path to reuse a fitted table.
Evaluation on the scenes used to fit the table is transductive.

A positive factor per class keeps the order of the masks of every class, so class-wise metrics (the standard AP) do
not change at all. Only comparisons across classes do.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from .config import REPO_ROOT

TABLE_DIR = Path(__file__).resolve().parent / "data" / "top1_calibration"
DEFAULT_TOP_K = 16
DEFAULT_MIN_VERTICES = 100
POWER_KEYS = ("top1_cal_range_power", "top1_cal_count_power", "top1_cal_scale_power")
COUNT_PRIOR = 0.1  # masks per scene added to every class's count
_Z90 = 1.645  # as cpp/src/semantics/size.cpp: a size range is a 90% interval
_MIN_EXTENT = 0.02


def validate(cfg: dict) -> None:
    """Types and ranges of the calibration entries of ``semantics`` (configuration loading)."""
    sem = cfg["semantics"]
    table = sem["top1_calibration_table"]
    if table is not None and (not isinstance(table, str) or not table.strip()):
        raise ValueError("semantics.top1_calibration_table must be builtin, transductive, null or a path")
    for key in POWER_KEYS:
        value = sem[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"semantics.{key} must be a finite non-negative number")


def _table_setting(cfg: dict) -> str | None:
    if cfg["inference"]["task"] in ("all", "instance-top1") and cfg["data"]["custom_classes"] is None:
        return cfg["semantics"]["top1_calibration_table"]
    return None


def transductive(cfg: dict) -> bool:
    """Whether the current run should fit a fresh table."""
    return _table_setting(cfg) == "transductive"


def table_path(cfg: dict) -> Path | None:
    name = _table_setting(cfg)
    if name in (None, "transductive"):
        return None
    if name == "builtin":
        return TABLE_DIR / f"{cfg['data']['vocabulary']}.json"
    path = Path(name)
    return path if path.is_absolute() or path.exists() else REPO_ROOT / path


def size_range_log_width(size_ranges: np.ndarray) -> np.ndarray:
    """log W_c of the (C, 8) size ranges; a class without ranges takes the median (zeros if none has ranges)."""
    r = np.asarray(size_ranges, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo = np.maximum(r[:, [0, 2, 4]], _MIN_EXTENT)
        hi = np.maximum(r[:, [1, 3, 5]], 1.2 * lo)
        log_width = (np.log(np.maximum((np.log(hi) - np.log(lo)) / (2 * _Z90), 0.15)).sum(axis=1)
                     + np.log(np.maximum((r[:, 7] - r[:, 6]) / (2 * _Z90), 0.1)))
    known = np.isfinite(r).all(axis=1) & np.isfinite(log_width)
    if not known.any():
        return np.zeros(len(r))
    return np.where(known, log_width, np.median(log_width[known]))


def _mask_statistics(labels, scores, indptr, leaves, point_to_leaf, num_leaves, min_vertices):
    leaf_size = np.bincount(point_to_leaf, minlength=int(num_leaves))
    cum = np.concatenate(([0], np.cumsum(leaf_size[leaves])))
    keep = (labels >= 0) & (cum[indptr[1:]] - cum[indptr[:-1]] >= min_vertices)
    return labels[keep], np.asarray(scores[keep], np.float64)


def _scene_statistics(scene_dir: Path, min_vertices: int) -> tuple[np.ndarray, np.ndarray]:
    """(labels, scores) of a scene's predicted Top-1 masks of at least ``min_vertices`` mesh vertices."""
    with (np.load(scene_dir / "instance_predictions" / "instances.npz", allow_pickle=False) as z,
          np.load(scene_dir / "partition.npz", allow_pickle=False) as partition):
        return _mask_statistics(z["labels"], z["scores"], z["region_indptr"], z["region_leaves"],
                                partition["point_to_leaf"], partition["num_leaves"], min_vertices)


def _prediction_table(cfg: dict, samples: Iterable[tuple[np.ndarray, np.ndarray]], sources: list[dict],
                      top_k: int, min_vertices: int) -> dict:
    from .data.labels import get_vocabulary

    vocabulary = cfg["data"]["vocabulary"]
    class_ids, class_names = get_vocabulary(vocabulary, cfg["data"]["custom_classes"])
    position = {int(c): i for i, c in enumerate(class_ids)}
    counts = [0] * len(class_ids)
    highest = [np.empty(0, np.float64) for _ in class_ids]
    num_scenes = 0
    for labels, scores in samples:
        num_scenes += 1
        for label in np.unique(labels):
            i = position[int(label)]
            observed = scores[labels == label]
            counts[i] += len(observed)
            highest[i] = np.sort(np.concatenate((highest[i], observed)))[::-1][:top_k].copy()
    if not num_scenes:
        raise ValueError("no Top-1 prediction scenes")
    # A class with only zero scores has no measured score scale; use the same fallback as an absent class.
    scale = [float(best.mean()) if len(best) and best[0] > 0 else None for best in highest]
    return {"vocabulary": vocabulary, "class_names": list(class_names), "counts": counts, "score_scale": scale,
            "statistic": "counts: labelled Top-1 masks per class; score_scale: mean of the class's top_k Top-1 scores",
            "top_k": top_k, "min_vertices": min_vertices, "num_scenes": num_scenes, "sources": sources}


def build_run_table(cfg: dict, run_dir: Path, scenes: list[str]) -> dict:
    """Fit the current run's raw predictions using exactly the requested scenes."""
    samples = (_scene_statistics(run_dir / "scenes" / scene, DEFAULT_MIN_VERTICES) for scene in scenes)
    return _prediction_table(cfg, samples, [{"run": str(run_dir), "scenes": len(scenes)}],
                             DEFAULT_TOP_K, DEFAULT_MIN_VERTICES)


def build_table(run_dirs: list[str | Path], *, top_k: int = DEFAULT_TOP_K,
                min_vertices: int = DEFAULT_MIN_VERTICES) -> dict:
    """Class counts and score scales of the Top-1 predictions of runs (their ``base`` directories) of one vocabulary."""
    from .config import load_config

    if top_k < 1 or min_vertices < 0:
        raise ValueError("top_k must be positive and min_vertices non-negative")
    vocabulary, sources, scene_dirs = None, [], []
    for run_dir in map(Path, run_dirs):
        cfg = load_config(run_dir / "resolved_config.yaml")
        if cfg["inference"]["task"] not in ("all", "instance-top1"):
            raise ValueError(f"{run_dir}: not a run with Top-1 predictions (inference.task)")
        if cfg["semantics"]["top1_calibration_table"] is not None:
            raise ValueError(f"{run_dir}: the run's Top-1 scores are already calibrated")
        key = (cfg["data"]["vocabulary"], tuple(cfg["data"]["custom_classes"] or ()))
        if vocabulary is not None and key != vocabulary:
            raise ValueError(f"{run_dir}: runs of different vocabularies cannot share a table")
        vocabulary = key
        manifest = run_dir / "split_manifest.csv"
        if manifest.is_file():
            scenes = [run_dir / "scenes" / name for name in manifest.read_text().splitlines()[1:]]
        else:
            scenes = sorted(p.parent.parent for p in run_dir.glob("scenes/*/instance_predictions/instances.npz"))
        if not scenes:
            raise ValueError(f"{run_dir}: no Top-1 predictions found")
        scene_dirs.extend(scenes)
        sources.append({"run": str(run_dir), "scenes": len(scenes)})
    if not sources:
        raise ValueError("no runs given")
    samples = (_scene_statistics(scene, min_vertices) for scene in scene_dirs)
    return _prediction_table(cfg, samples, sources, top_k, min_vertices)


def read_table(path: str | Path, class_names: list[str]) -> tuple[np.ndarray, np.ndarray, int]:
    """(counts, score scales with nan for classes without masks, number of scenes) of a table of this vocabulary."""
    try:
        table = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"Top-1 calibration table not found: {path}") from None
    if table.get("class_names") != list(class_names):
        raise ValueError(f"{path}: Top-1 calibration table does not match the vocabulary's classes")
    counts = np.asarray(table.get("counts"), np.float64)
    scale = np.asarray([np.nan if s is None else s for s in table.get("score_scale", [])], np.float64)
    num_scenes = table.get("num_scenes")
    if (counts.shape != (len(class_names),) or scale.shape != counts.shape or not np.isfinite(counts).all()
            or (counts < 0).any() or not (np.isnan(scale) | (scale > 0)).all()
            or type(num_scenes) is not int or num_scenes < 1):
        raise ValueError(f"{path}: malformed Top-1 calibration table")
    return counts, scale, num_scenes


def factors(counts: np.ndarray, scale: np.ndarray, num_scenes: int, log_width: np.ndarray,
            powers: tuple[float, float, float]) -> np.ndarray:
    """The per-class factors (float64, maximum 1) of the statistics and exponents (range, count, scale)."""
    known = np.isfinite(scale)
    log_scale = np.log(np.where(known, scale, np.median(scale[known]) if known.any() else 1.0))
    log_factor = -(powers[0] * log_width + powers[1] * np.log(counts + COUNT_PRIOR * num_scenes)
                   + powers[2] * log_scale)
    out = np.exp(log_factor - log_factor.max())
    if not (np.isfinite(out).all() and (out > 0).all()):
        raise ValueError("Top-1 calibration factors underflow; lower the exponents")
    return out


@functools.lru_cache(maxsize=None)
def _cached_factors(path: str, mtime_ns: int, powers: tuple[float, float, float], class_names: tuple[str, ...],
                    ranges: bytes) -> np.ndarray:
    counts, scale, num_scenes = read_table(path, list(class_names))
    log_width = size_range_log_width(np.frombuffer(ranges, np.float64).reshape(len(class_names), 8))
    out = factors(counts, scale, num_scenes, log_width, powers)
    out.setflags(write=False)
    return out


def class_factors(cfg: dict, class_names: list[str], size_ranges: np.ndarray,
                  scene_result: dict | None = None) -> np.ndarray | None:
    """Read the configured table, or fit a standalone scene to its own predictions."""
    powers = tuple(float(cfg["semantics"][key]) for key in POWER_KEYS)
    if transductive(cfg) and scene_result is not None:
        r = scene_result
        sample = _mask_statistics(r["labels"], r["scores"], r["regions"].indptr, r["regions"].leaves,
                                  r["point_to_leaf"], r["num_leaves"], DEFAULT_MIN_VERTICES)
        table = _prediction_table(cfg, [sample], [], DEFAULT_TOP_K, DEFAULT_MIN_VERTICES)
        return factors(np.asarray(table["counts"]), np.asarray(table["score_scale"], np.float64),
                       1, size_range_log_width(size_ranges), powers)
    path = table_path(cfg)
    if path is None:
        return None
    try:
        mtime_ns = path.stat().st_mtime_ns
    except FileNotFoundError:
        raise FileNotFoundError(f"Top-1 calibration table not found: {path}") from None
    return _cached_factors(str(path), mtime_ns, powers, tuple(class_names),
                           np.ascontiguousarray(size_ranges, np.float64).tobytes())


def calibrate(labels: np.ndarray, scores: np.ndarray, class_ids: np.ndarray, class_factor: np.ndarray) -> np.ndarray:
    """Top-1 scores times the factor of their label's class (unlabelled masks, label < 0, keep their score)."""
    labels = np.asarray(labels, np.int64)
    scores = np.asarray(scores)
    lookup = np.ones(int(np.max(class_ids)) + 2, np.float64)  # the last entry serves label -1
    lookup[np.asarray(class_ids, np.int64)] = class_factor
    return (scores.astype(np.float64) * lookup[np.where(labels >= 0, labels, -1)]).astype(scores.dtype)


def calibrate_outputs(outputs: dict, class_ids: np.ndarray, class_factor: np.ndarray) -> None:
    """Scale each Top-1 list by its committed labels, including the optional deduplicated pool."""
    outputs["scores"] = calibrate(outputs["labels"], outputs["scores"], class_ids, class_factor)
    if "dedup_scores" in outputs:
        outputs["dedup_scores"] = calibrate(outputs["dedup_labels"], outputs["dedup_scores"], class_ids, class_factor)


def provenance(cfg: dict) -> dict | None:
    """Run metadata of the configured calibration (None: off)."""
    if transductive(cfg):
        return {"mode": "transductive"}
    path = table_path(cfg)
    if path is None:
        return None
    raw = path.read_bytes()
    table = json.loads(raw)
    return {"mode": "builtin" if _table_setting(cfg) == "builtin" else "file",
            "table": str(path), "table_sha256": hashlib.sha256(raw).hexdigest(),
            "num_scenes": table.get("num_scenes"), "top_k": table.get("top_k"), "sources": table.get("sources"),
            "powers": {key: float(cfg["semantics"][key]) for key in POWER_KEYS}}
