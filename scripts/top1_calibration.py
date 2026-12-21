#!/usr/bin/env python3
"""Build a ``semantics.top1_calibration_table``: per-class statistics of the pipeline's own Top-1 predictions.

For every class of the runs' vocabulary the table holds the number of labelled Top-1 masks (of at least
``--min-vertices`` mesh vertices) and the mean of the class's ``--top-k`` highest Top-1 scores over all scenes of
the given runs. No labels are read: a run is the ``base`` directory of ``python -m ov3d_refine.cli run`` with
``--task instance-top1`` or ``all``, made without a calibration table. ``src/ov3d_refine/top1_calibration.py``
turns the table into one score factor per class.

The scenes of the runs decide what the calibration is. Runs on other scenes than the evaluated ones give an
inductive table. The evaluated run itself gives a transductive one, built from the predictions (not the labels) of
the very scenes it is applied to; say so when reporting its results:

    python -m ov3d_refine.cli run --dataset scannet200 --task instance-top1 --out runs/top1
    python scripts/top1_calibration.py --runs runs/top1/base --out runs/top1/top1_calibration.json
    python -m ov3d_refine.cli evaluate-nms-budgets --joint-run runs/top1/base --budgets 100 --include-complete \\
        --compare-top1-calibration runs/top1/top1_calibration.json --out runs/top1/comparison.json

The comparison leaves the raw predictions unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ov3d_refine.top1_calibration import DEFAULT_MIN_VERTICES, DEFAULT_TOP_K, build_table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", required=True, metavar="RUN_BASE",
                        help="base directories of uncalibrated runs with Top-1 predictions, all of one vocabulary")
    parser.add_argument("--out", required=True, help="output JSON table")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="scores per class in the score scale (default 16)")
    parser.add_argument("--min-vertices", type=int, default=DEFAULT_MIN_VERTICES,
                        help="smallest counted mask in mesh vertices (default 100)")
    args = parser.parse_args()
    table = build_table(args.runs, top_k=args.top_k, min_vertices=args.min_vertices)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=1) + "\n")
    seen = sum(1 for count in table["counts"] if count)
    print(f"wrote {out}: {table['num_scenes']} scenes, {sum(table['counts'])} masks, "
          f"{seen} of {len(table['counts'])} classes predicted")


if __name__ == "__main__":
    main()
