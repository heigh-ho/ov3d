#!/usr/bin/env python3
"""Recompute scene-pooled uncertainty and paired tests from saved predictions."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np

from ov3d_refine.evaluate.statistics import DEFAULT_SEED, METRICS, compute_statistics, load_evidence, scene_groups


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Bootstrap pooled dataset mIoU/AP/AP50 and test a paired saved-prediction variant. No inference.",
        epilog="Example: python scripts/statistical_tests.py --reference runs/ablations_replica/full/accuracy/base "
               "--variant runs/ablations_replica/no_size_prior/accuracy/base --vocabulary replica51 "
               "--prepared-root /path/to/prepared/replica64 --out /tmp/replica_size_statistics.json")
    p.add_argument("--reference", required=True, type=Path, help="reference run/base directory containing scenes/ and aggregate/")
    p.add_argument("--variant", type=Path, help="optional variant run/base; must contain exactly the same scenes")
    p.add_argument("--prepared-root", type=Path,
                   help="prepared scene GT; optional for --metrics miou when saved confusion exists")
    p.add_argument("--vocabulary", required=True, choices=("scannet20", "scannet200", "replica51", "scannetpp100"))
    p.add_argument("--out", required=True, type=Path, help="new JSON report path; existing files are not overwritten")
    p.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS),
                   help="metrics to recompute (default: miou ap ap50); AP uses Top-1 ranked predictions")
    p.add_argument("--resamples", type=int, default=2000, help="bootstrap samples and Monte Carlo swaps (default: 2000)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help=f"NumPy RNG seed (default: {DEFAULT_SEED})")
    p.add_argument("--batch-size", type=int, default=16, help="resamples evaluated together to bound memory (default: 16)")
    p.add_argument("--workers", type=int, default=1, help="processes for initial GT/mask matching only (default: 1)")
    p.add_argument("--group-by", choices=("scene", "room"), default="scene",
                   help="sampling/swap unit: scene (default), or room (ScanNet sceneXXXX_YY scans together)")
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    if args.out.exists():
        p.error(f"output already exists: {args.out}; choose a new report path")
    if args.resamples < 2 or args.batch_size < 1 or args.workers < 1 or args.seed < 0:
        p.error("resamples must be >=2, batch-size/workers >=1, and seed >=0")
    if len(set(args.metrics)) != len(args.metrics):
        p.error("--metrics must not contain duplicates")
    checkpoints = {}
    def progress(stage, done, total):
        bucket = min(10, done * 10 // total)
        if bucket != checkpoints.get(stage):
            print(f"[{stage}] {done}/{total}", file=sys.stderr, flush=True)
            checkpoints[stage] = bucket
    try:
        reference, ref_source = load_evidence(args.reference, args.vocabulary, args.metrics,
            prepared_root=args.prepared_root, workers=args.workers, progress=progress)
        variant = var_source = None
        if args.variant is not None:
            variant, var_source = load_evidence(args.variant, args.vocabulary, args.metrics,
                prepared_root=args.prepared_root, workers=args.workers, progress=progress)
        report = compute_statistics(reference, variant, metrics=args.metrics, resamples=args.resamples,
            seed=args.seed, batch_size=args.batch_size, groups=scene_groups(reference.scenes, args.group_by),
            progress=progress)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        p.error(str(exc))
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                                  text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True,
                                    text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = None, None
    try:
        package_version = importlib.metadata.version("ov3d_refine")
    except importlib.metadata.PackageNotFoundError:
        package_version = None
    report.update(created_at=datetime.now(timezone.utc).isoformat(),
                  provenance={"reference": ref_source, "variant": var_source,
                              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                           "ov3d_refine": package_version, "git_commit": revision,
                                           "git_worktree_dirty": dirty}},
                  command=[str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)])
    report["settings"]["group_by"] = args.group_by
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for metric, values in report["metrics"].items():
        ref = values["reference"]
        standard_error = "n/a" if ref["bootstrap_se"] is None else f"{ref['bootstrap_se']:.4f}"
        line = f"{metric}: reference={ref['point']:.4f}, bootstrap SE={standard_error}"
        if "paired" in values:
            pair = values["paired"]
            line += f", delta={pair['delta']:+.4f}, p={pair['randomization_p_two_sided']:.6g}, CI95={pair['bootstrap_ci95']}"
        print(line)
    print(f"Report: {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
