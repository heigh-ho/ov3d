#!/usr/bin/env python3
"""Build a ``models.class_calibration`` table: per-class logit statistics of YOLOE's own detections on unlabelled
reference images that contain none of the evaluated scenes.

For the vocabulary selected by ``--config`` and ``--dataset``, YOLOE runs exactly as in the pipeline (same
checkpoint, prompts, posterior heads, image size, confidence and detection limit) on every reference image.
Every retained detection has one class logit per class, ``logit(p_c)`` of the posterior the pipeline streams
into the scene. A class's offset
``b_c`` is the mean of its ``--fraction`` highest logits over all detections (with the same fraction for every
class and reference size). No labels are read.

A reference is a directory of images (``*.jpg``, ``*.jpeg``, ``*.png``, sorted) or a configuration file, whose
prepared split contributes every scene's candidate frames. The packaged tables
(``src/ov3d_refine/data/class_calibration/<vocabulary>.json``) are computed on the 5000 images of COCO val2017:

    python scripts/class_calibration.py --config configs/base.yaml --dataset scannet200 --reference /path/to/val2017 \\
        --out src/ov3d_refine/data/class_calibration/scannet200.json
    python scripts/class_calibration.py --config configs/base.yaml --dataset replica --reference /path/to/val2017 \\
        --out src/ov3d_refine/data/class_calibration/replica51.json
    python scripts/class_calibration.py --config configs/base.yaml --dataset scannetpp_v2 --reference /path/to/val2017 \\
        --out src/ov3d_refine/data/class_calibration/scannetpp100.json

References are refused when an image lies under the calibrated configuration's prepared or raw data roots, or is
byte-identical to one of its prepared colour frames. ``--override key=value`` applies to ``--config`` (e.g.
``paths.cache_root=...`` for the prompt-embedding cache); the configuration's own calibration settings are ignored.
``--dataset`` selects only the calibration target. Configuration references use their own default selection;
use a saved ``resolved_config.yaml`` to reference a particular dataset independently of that default.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ov3d_refine.config import DATASETS, load_config  # noqa: E402
from ov3d_refine.data.scannet import load_frameset  # noqa: E402
from ov3d_refine.models.calibration import model_signature  # noqa: E402
from ov3d_refine.runtime.cache import sha256_file  # noqa: E402

NO_CALIBRATION = ["models.class_calibration=none"]  # the table is built from raw (uncalibrated) logits

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")
MIN_TOP_DETECTIONS = 200
CV2_FLAGS = cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION  # as the pipeline decodes colour frames


def reference_images(reference: str) -> tuple[str, list[str]]:
    """(name, image paths) of a reference: a configuration's prepared split, or an image directory."""
    path = Path(reference)
    if path.is_dir():
        files = sorted(str(p) for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        return path.name, files
    cfg = load_config(path, NO_CALIBRATION)
    root = cfg["paths"]["prepared_root"]
    scenes = Path(root, "split.txt").read_text().split()
    files = [p for scene in scenes for p in load_frameset(scene, root).color_paths]
    return f"{Path(root).name} ({len(scenes)} scenes)", files


def read_image(path: str) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, np.uint8), CV2_FLAGS)
    if image is None:
        raise OSError(f"cannot decode image {path}")
    return image


def detection_logits(yoloe, files: list[str], pool: ThreadPoolExecutor) -> np.ndarray:
    """Class logits (N, C) float32 of every detection YOLOE retains on ``files``."""
    rows = []
    step = yoloe.batch
    pending = pool.map(read_image, files[:step])
    for start in range(0, len(files), step):
        images = list(pending)
        pending = pool.map(read_image, files[start + step:start + 2 * step])
        for prediction in yoloe.encode_bgr(images, list(range(start, start + len(images)))):
            if len(prediction.scores):
                p = np.clip(prediction.class_scores.astype(np.float64), 1e-7, 1 - 1e-7)
                rows.append((np.log(p) - np.log1p(-p)).astype(np.float32))
    return np.concatenate(rows) if rows else np.zeros((0, len(yoloe.class_names)), np.float32)


def top_fraction_mean(logits: np.ndarray, fraction: float) -> np.ndarray:
    k = max(1, int(round(fraction * len(logits))))
    return np.partition(logits, len(logits) - k, axis=0)[-k:].astype(np.float64).mean(axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="configuration of the vocabulary to calibrate")
    parser.add_argument("--dataset", choices=DATASETS, help="dataset to calibrate (default: configuration's selection)")
    parser.add_argument("--reference", action="append", required=True,
                        help="configuration (its prepared split's candidate frames) or image directory; repeatable")
    parser.add_argument("--fraction", type=float, default=0.005, help="top fraction of detections per class")
    parser.add_argument("--out", required=True,
                        help="output table; to replace a packaged table, pass "
                             "src/ov3d_refine/data/class_calibration/<vocabulary>.json explicitly")
    parser.add_argument("--override", action="append", default=[], help="key=value override of --config")
    parser.add_argument("--device", help="inference device (default: models.device)")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N images of each reference")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")

    import torch

    from ov3d_refine.models.yoloe import YoloE

    cfg = load_config(args.config, [*args.override, *NO_CALIBRATION], dataset=args.dataset)
    vocabulary = cfg["data"]["vocabulary"]
    device = torch.device(args.device or cfg["models"]["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    yoloe = YoloE(cfg, device)
    started = time.perf_counter()
    excluded_roots = [Path(cfg["paths"][key]).resolve() for key in ("prepared_root", "raw_root") if cfg["paths"][key]]
    own_root = cfg["paths"]["prepared_root"]
    own_frames = [p for scene in Path(own_root, "split.txt").read_text().split()
                  for p in load_frameset(scene, own_root).color_paths]
    logits, references = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        own_hashes = set(pool.map(sha256_file, own_frames))
        for reference in args.reference:
            name, files = reference_images(reference)
            if args.limit:
                files = files[:args.limit]
            if not files:
                raise SystemExit(f"{reference}: no images")
            if any(Path(f).resolve().is_relative_to(root) for f in files for root in excluded_roots) or \
                    own_hashes.intersection(pool.map(sha256_file, files)):
                raise SystemExit(f"{reference}: reference images include the calibrated configuration's scenes")
            part = detection_logits(yoloe, files, pool)
            logits.append(part)
            references.append({"reference": name, "images": len(files), "detections": len(part)})
            print(f"{name}: {len(files)} images, {len(part)} detections "
                  f"({time.perf_counter() - started:.0f} s)", flush=True)
    logits = np.concatenate(logits)
    if not len(logits):
        raise SystemExit("no detections on the reference images")
    if args.fraction * len(logits) < MIN_TOP_DETECTIONS:
        print(f"warning: the top {args.fraction:g} of {len(logits)} detections is fewer than {MIN_TOP_DETECTIONS} "
              "per class; use more reference images (several thousand frames)", file=sys.stderr)
    offsets = top_fraction_mean(logits, args.fraction)
    table = {
        "vocabulary": vocabulary,
        "class_names": yoloe.class_names,
        "offsets": [round(float(x), 6) for x in offsets],
        "statistic": "mean of the top fraction of each class's logits over all detections",
        "fraction": args.fraction,
        "references": references,
        "num_detections": int(len(logits)),
        "model": model_signature(cfg, precision=yoloe.provenance["precision"]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1) + "\n")
    print(f"wrote {out}: {len(offsets)} classes, mean offset {offsets.mean():.3f}, std {offsets.std():.3f}")


if __name__ == "__main__":
    main()
