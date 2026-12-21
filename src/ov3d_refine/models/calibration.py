"""Label-free per-class calibration of YOLOE's class posteriors (``models.class_calibration``).

YOLOE scores every class by a sigmoid of a text-prompt logit, and the level those logits reach differs between
classes. ``b_c``, the mean of the top fraction of class c's logits over YOLOE's own detections on unlabelled
reference images that contain none of the evaluated scenes (``scripts/class_calibration.py``), measures how strongly
the class's prompts respond at best; one table per vocabulary lives in ``data/class_calibration/<vocabulary>.json``.
With ``class_calibration: table`` every mask's class-c logit is shifted
by ``-lambda * b_c`` before the posteriors enter the scene: classes are compared relative to their own response
level.

The shift is applied after the prediction cache (cached predictions stay valid) in odds form,
``p' = p / (p + (1 - p) * exp(lambda * b_c)) = sigmoid(logit(p) - lambda * b_c)``, which needs no logarithms.
"""
from __future__ import annotations

import json
import math
import threading
from pathlib import Path

import numpy as np

TABLE_DIR = Path(__file__).resolve().parents[1] / "data" / "class_calibration"
MODES = ("none", "table")
# Model settings that change the class logits or the set of detections: a table is only valid for the same ones
# (precision is recorded but not compared, allowing the same table on CUDA and non-CUDA devices).
SIGNATURE_KEYS = ("checkpoint", "prompts", "posterior_heads", "imgsz", "confidence", "max_det")

_LOCK = threading.Lock()
_ODDS: dict[tuple, np.ndarray] = {}


def prompts_sha256(cfg: dict) -> str:
    """SHA-256 of the configured vocabulary's prompt list (the class logits depend on the prompt strings)."""
    import hashlib

    from ..data.labels import get_vocabulary
    from ..data.prompts import class_prompts

    prompts, owner = class_prompts(get_vocabulary(cfg["data"]["vocabulary"],
                                                cfg["data"]["custom_classes"])[1], cfg["models"]["prompts"])
    blob = json.dumps({"prompts": prompts, "owner": owner}, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def checkpoint_hash(cfg: dict) -> str:
    """SHA-256 of the configured YOLOE checkpoint file (memoised)."""
    from ..runtime.cache import checkpoint_sha256
    from ._common import checkpoint_path

    return checkpoint_sha256(checkpoint_path(cfg, cfg["models"]["checkpoint"]))


def model_signature(cfg: dict, precision: str) -> dict:
    """The YOLOE settings a calibration table is computed with (``scripts/class_calibration.py``); ``precision``
    is the one YOLOE ran with (float16 on CUDA, float32 elsewhere)."""
    out = {key: cfg["models"][key] for key in SIGNATURE_KEYS}
    out["precision"] = precision
    out["prompts_sha256"] = prompts_sha256(cfg)
    out["checkpoint_sha256"] = checkpoint_hash(cfg)
    return out


def table_path(cfg: dict) -> Path:
    """The configured offset table: ``models.class_calibration_table``, or the vocabulary's packaged table.

    A relative path is resolved against the packaged tables' directory; a directory holds one
    ``<vocabulary>.json`` table per vocabulary.
    """
    name = cfg["models"]["class_calibration_table"]
    file_name = f"{cfg['data']['vocabulary']}.json"
    if name is None:
        return TABLE_DIR / file_name
    path = Path(name)
    path = path if path.is_absolute() else TABLE_DIR / path
    return path / file_name if path.is_dir() else path


def read_table(path: str | Path, class_names: list[str], cfg: dict, *, verify_table: bool = True) -> np.ndarray:
    """Load per-class offsets, optionally checking their vocabulary and model provenance."""
    try:
        table = json.loads(Path(path).read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"class calibration table not found: {path}") from None
    b = np.asarray(table.get("offsets"), np.float64)
    if b.shape != (len(class_names),) or not np.isfinite(b).all():
        raise ValueError(f"{path}: offsets must be one finite number per class")
    if not verify_table:
        return b
    if table.get("class_names") != list(class_names):
        raise ValueError(f"{path}: class calibration table does not match the vocabulary's classes")
    model = table.get("model")
    if not isinstance(model, dict):
        raise ValueError(f"{path}: class calibration table records no model signature")
    for key in SIGNATURE_KEYS:
        if key not in model:
            raise ValueError(f"{path}: class calibration table missing model signature field {key!r}")
        recorded = model[key]
        if recorded != cfg["models"][key]:
            raise ValueError(f"{path}: table computed with models.{key}={recorded!r}, "
                             f"configured {cfg['models'][key]!r}")
    for key, actual in (("prompts_sha256", prompts_sha256), ("checkpoint_sha256", checkpoint_hash)):
        if model.get(key) != actual(cfg):
            raise ValueError(f"{path}: table computed with other {key.split('_')[0]}s than the configured ones "
                             f"({key} {model.get(key)!r}); recompute it with scripts/class_calibration.py")
    return b


def logit_offsets(cfg: dict, class_names: list[str], *, verify_table: bool = True) -> np.ndarray | None:
    """The shift subtracted from every mask's class logits (float64, one per class), None when it is off
    (validate: a calibration that is on has lambda > 0)."""
    m = cfg["models"]
    if m["class_calibration"] == "none":
        return None
    return float(m["class_calibration_lambda"]) * read_table(table_path(cfg), class_names, cfg,
                                                             verify_table=verify_table)


def odds_factors(cfg: dict, class_names: list[str], *, verify_table: bool = True) -> np.ndarray | None:
    """``exp(logit_offsets)`` (float32, one per class) of the configured calibration, None when it is off."""
    m = cfg["models"]
    if m["class_calibration"] == "none":
        return None
    key = (m["class_calibration"], float(m["class_calibration_lambda"]), str(table_path(cfg)),
           tuple(m[k] for k in SIGNATURE_KEYS), tuple(class_names), verify_table)
    with _LOCK:
        odds = _ODDS.get(key)
        if odds is None:
            with np.errstate(over="ignore", under="ignore"):
                odds = np.exp(logit_offsets(cfg, class_names, verify_table=verify_table)).astype(np.float32)
            if not np.isfinite(odds).all() or (odds <= 0).any():
                raise ValueError(f"{table_path(cfg)}: lambda * offsets overflow the posterior odds")
            _ODDS[key] = odds
    return odds


def calibrate(class_scores: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """The (N, C) class posteriors of masks shifted by the odds factors."""
    p = np.asarray(class_scores, np.float32)
    return p / (p + (1.0 - p) * odds[None, :])


def validate(cfg: dict) -> None:
    """Types and ranges of the calibration entries of ``models`` (configuration loading). The table itself is checked
    by ``check`` when a run starts, so that commands that do not calibrate (prepare, evaluate, the table
    script) do not need it."""
    models_cfg = cfg["models"]
    mode = models_cfg["class_calibration"]
    if mode not in MODES:
        raise ValueError(f"models.class_calibration must be one of {', '.join(MODES)}, got {mode!r}")
    lam = models_cfg["class_calibration_lambda"]
    if type(lam) not in (int, float) or not math.isfinite(lam) or lam < 0:
        raise ValueError("models.class_calibration_lambda must be a finite non-negative number")
    table = models_cfg["class_calibration_table"]
    if table is not None and (not isinstance(table, str) or not table.strip()):
        raise ValueError("models.class_calibration_table must be null or a path")
    if mode != "none" and lam == 0:
        raise ValueError(f"models.class_calibration={mode} needs models.class_calibration_lambda > 0 (0 is a no-op; "
                         "use class_calibration: none)")


def check(cfg: dict) -> None:
    """Read and verify the configured table (vocabulary, model signature, finite float32 odds) before inference
    starts; no-op when calibration is off."""
    if cfg["models"]["class_calibration"] == "none":
        return
    from ..data.labels import get_vocabulary

    odds_factors(cfg, get_vocabulary(cfg["data"]["vocabulary"])[1])


def provenance(cfg: dict) -> dict | None:
    """Mode, lambda, table path and table sha256 of the configured calibration (run metadata), None when off."""
    m = cfg["models"]
    if m["class_calibration"] == "none":
        return None
    import hashlib

    path = table_path(cfg)
    return {"mode": m["class_calibration"], "lambda": float(m["class_calibration_lambda"]), "table": str(path),
            "table_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
