"""Pair frame-budget accuracy with stage-timed latency for all four outputs."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from ov3d_refine.cli import _positive_int, _read_split
from ov3d_refine.config import DATASETS, config_hash, load_config
from ov3d_refine.data.labels import SCANNET200_VALIDATION_IDS
from ov3d_refine.evaluate.run_eval import read_accuracy_summary

UNIFORM = {"uniform16": 16, "uniform32": 32, "uniform64": 64, "uniform200": 200}
STRIDES = {"stride10": 10, "stride5": 5}
CONDITIONS = ["uniform16", "uniform32", "uniform64", "stride10", "stride5"]
CLI = [sys.executable, "-m", "ov3d_refine.cli"]
FIELDS = ("dataset", "condition", "scenes", "frames_min", "frames_mean", "frames_max",
          "ranked_top1_ap", "ranked_top1_ap50", "vertex_miou", "all_outputs_seconds_per_scene", "device",
          "accuracy_source", "latency_source", "semantic_num_classes_eligible")


def load_json(path):
    return json.loads(path.read_text())


def save_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1) + "\n")
    tmp.replace(path)


def dispatch(*args):
    command = [*CLI, *map(str, args)]
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def prepared_frames(prepared, scenes, budget, stride):
    """Read the exact selected IDs so a changed frame list invalidates saved results."""
    counts, digest = [], hashlib.sha256()
    for scene in scenes:
        meta = load_json(prepared / scene / "meta.json")
        ids = np.load(prepared / scene / "frame_ids.npy", allow_pickle=False).tolist()
        if ids != meta["frame_ids"] or any(b <= a for a, b in zip(ids, ids[1:])):
            raise ValueError(f"{prepared / scene}: frame IDs disagree with metadata or temporal order")
        n = meta["num_frames_valid_pose"]
        expected = min(n, budget) if budget is not None else (n + stride - 1) // stride
        if (meta["max_candidate_frames"] != budget or meta.get("frame_stride") != stride
                or len(ids) != expected or len(ids) != meta["num_candidates"] or not ids):
            raise ValueError(f"{prepared / scene}: prepared frames differ from the requested sampling policy")
        digest.update(json.dumps([scene, ids]).encode())
        counts.append(len(ids))
    return counts, digest.hexdigest()


def verify_output_header(directory, cfg, scenes):
    saved = load_config(directory / "resolved_config.yaml")
    expected = {**cfg, "inference": {**cfg["inference"], "task": "all"}}
    if config_hash(saved, exclude=("_meta",)) != config_hash(expected, exclude=("_meta",)):
        raise ValueError(f"{directory}: saved configuration differs from requested all-output run")
    if (directory / "split_manifest.csv").read_text().splitlines() != ["scan_id", *scenes]:
        raise ValueError(f"{directory}: saved validation split differs from the requested split")


def read_latency(path, num_scenes, repeats):
    latency = load_json(path)
    meta = latency["meta"]
    base = latency["summary"].get("base", {})
    if (meta.get("status") != "complete" or meta.get("tasks") != ["all"]
            or meta.get("mode") != "uncached" or meta.get("timing") != "stages"
            or meta.get("stage_timing") is not True or meta.get("repeats") != repeats
            or meta.get("num_scenes") != num_scenes or base.get("n") != num_scenes * repeats):
        raise ValueError(f"{path}: invalid or incomplete all-output stage timing")
    # Stage intervals can overlap. Use the mean of the measured scene wall times.
    seconds = base.get("mean")
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{path}: invalid mean scene latency")
    return seconds, meta["gpu_name"] or meta["exclusive_gpu"]


def run_condition(args, condition, scenes, split, base_cfg):
    work = args.out / args.dataset / condition
    prepared = (args.prepared_root / args.dataset / condition if args.prepared_root else work / "prepared")
    if condition == "uniform64":
        prepared = Path(base_cfg["paths"]["prepared_root"]).resolve()
    budget, stride = UNIFORM.get(condition), STRIDES.get(condition)
    overrides = [f"views.max_candidate_frames={budget if budget is not None else 'null'}"]
    if stride is not None:
        overrides.append(f"views.frame_stride={stride}")
    overrides.append("paths.prepared_root=" + json.dumps(str(prepared)))
    options = ["--config", str(args.config), "--dataset", args.dataset]
    for item in overrides:
        options.extend(["--override", item])
    cfg = load_config(args.config, overrides, dataset=args.dataset)
    device = args.device or cfg["models"]["device"]
    run = work / "accuracy"
    bench = work / "latency"
    prepare_args = ["prepare", *options, "--workers", args.prepare_workers, "--report", work / "prepare.json",
                    "--out-root", prepared, "--split-file", split]
    common = [*options, "--split", split, "--device", device, "--task", "all"]
    if args.threads_per_worker:
        common.extend(["--threads-per-worker", args.threads_per_worker])
    accuracy_dir = run / "base"
    accuracy_args = ["run", *common, "--out", run, "--mode", "uncached",
                     "--fail-fast", "--evaluate", "--eval-workers", args.eval_workers]
    latency_args = ["benchmark", *common, "--out", bench, "--repeats", args.repeats, "--timing", "stages"]
    commands = {"prepare": prepare_args, "accuracy": accuracy_args, "latency": latency_args}
    if args.dry_run:
        for stage, command in commands.items():
            if args.phase in ("all", stage):
                print(shlex.join([*CLI, *map(str, command)]))
        return
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (args.phase in ("all", "prepare") and
                not all((prepared / scene / "meta.json").is_file() for scene in scenes)):
            dispatch(*prepare_args)
        counts, frame_hash = prepared_frames(prepared, scenes, budget, stride)
        if args.phase == "prepare":
            return
        protocol = {"config_hash": config_hash(cfg, exclude=("_meta",)), "frames_sha256": frame_hash,
                    "scenes": scenes, "device": device, "host": socket.gethostname(),
                    "task": "all", "timing": "stages",
                    "threads_per_worker": args.threads_per_worker, "repeats": args.repeats}
        marker = work / "protocol.json"
        if marker.is_file() and protocol != load_json(marker):
            raise ValueError(f"{work}: experiment settings or selected inputs changed; use a new output directory")
        accuracy_path = accuracy_dir / "aggregate" / "summary.json"
        latency_path = bench / "latency_summary.json"
        for directory in (accuracy_dir, bench):
            if (directory / "resolved_config.yaml").exists():
                verify_output_header(directory, cfg, scenes)
        if not marker.exists() and args.phase != "collect":
            save_json(marker, protocol)
        if args.phase in ("all", "accuracy") and not accuracy_path.is_file():
            dispatch(*accuracy_args)
        if args.phase in ("all", "latency") and not latency_path.is_file():
            dispatch(*latency_args)
        if args.phase == "accuracy" and not latency_path.is_file():
            return
        verify_output_header(bench, cfg, scenes)
        seconds, hardware = read_latency(latency_path, len(scenes), args.repeats)
        if args.phase in ("all", "collect") or accuracy_path.is_file():
            verify_output_header(accuracy_dir, cfg, scenes)
            used_frames = hashlib.sha256()
            for scene in scenes:
                info = load_json(accuracy_dir / "scenes" / scene / "scene_info.json")
                used_frames.update(json.dumps([scene, info["context"]["frame_ids"]]).encode())
            if used_frames.hexdigest() != frame_hash:
                raise ValueError(f"{accuracy_dir}: inference used different frames than the prepared scenes")
            accuracy = read_accuracy_summary(accuracy_dir, cfg["data"]["vocabulary"])
            if accuracy["num_scenes"] != len(scenes):
                raise ValueError(f"{accuracy_dir}: incomplete accuracy result")
            scores = [accuracy[field] for field in ("ap", "ap50", "miou")]
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in scores):
                raise ValueError(f"{work}: invalid accuracy value")
            values = [args.dataset, condition, len(scenes), min(counts), statistics.mean(counts), max(counts),
                      *(value * 100 for value in scores), seconds, hardware, str(accuracy_path), str(latency_path),
                      accuracy.get("semantic_num_classes_eligible")]
            save_json(work / "result.json", dict(zip(FIELDS, values)))


def write_table(directory, conditions):
    with (directory / ".table.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for name in conditions:
            condition = directory / name
            path = condition / "result.json"
            if path.is_file():
                row = load_json(path)
                # Partial sweeps may share a dataset directory with older Top-1-only rows.
                if "all_outputs_seconds_per_scene" not in row:
                    continue
                if (row["dataset"] == "scannet200"
                        and row.get("semantic_num_classes_eligible") != len(SCANNET200_VALIDATION_IDS)):
                    summary = read_accuracy_summary(condition / "accuracy" / "base", "scannet200")
                    row.update(vertex_miou=100 * summary["miou"],
                               semantic_num_classes_eligible=summary["semantic_num_classes_eligible"])
                rows.append(row)
        if rows:
            tmp = directory / "frame_budget.tmp"
            with tmp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(directory / "frame_budget.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--conditions", help="comma-separated subset of the dataset's conditions")
    parser.add_argument("--split", type=Path, help="override the dataset's validation split")
    parser.add_argument("--prepared-root", type=Path, help="parent of DATASET/CONDITION prepared trees")
    parser.add_argument("--device", help="device for inference and isolated timing")
    parser.add_argument("--threads-per-worker", type=int, default=0)
    parser.add_argument("--prepare-workers", type=_positive_int, default=4)
    parser.add_argument("--eval-workers", type=_positive_int, default=4)
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--phase", choices=["all", "prepare", "accuracy", "latency", "collect"], default="all")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    available = CONDITIONS + (["uniform200"] if args.dataset == "replica" else [])
    requested = args.conditions.split(",") if args.conditions else available
    if len(set(requested)) != len(requested) or any(name not in available for name in requested):
        parser.error(f"--conditions must select distinct names from {', '.join(available)}")
    if args.threads_per_worker < 0:
        parser.error("--threads-per-worker must be nonnegative")
    args.out = args.out.resolve()
    args.config = args.config.resolve()
    if args.prepared_root:
        args.prepared_root = args.prepared_root.resolve()
    cfg = load_config(args.config, dataset=args.dataset)
    split = args.split.resolve() if args.split else ROOT / cfg["data"]["split_file"]
    scenes = _read_split(str(split))
    if not scenes or len(set(scenes)) != len(scenes):
        parser.error("the split must contain distinct scene IDs")
    for name in requested:
        run_condition(args, name, scenes, split, cfg)
        if not args.dry_run and args.phase != "prepare":
            write_table(args.out / args.dataset, available)


if __name__ == "__main__":
    main()
