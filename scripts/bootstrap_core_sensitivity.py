"""Paired room-bootstrap intervals for two contrasts from run_core_sensitivity.py.

Example: OPENBLAS_NUM_THREADS=1 python scripts/bootstrap_core_sensitivity.py build/core_sensitivity/replica
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ov3d_refine.evaluate.instance import ap_matrix, category_protocol, summarize
from ov3d_refine.evaluate.statistics import scene_groups

CONTRASTS = (("sigma_0.075", "sigma_0.3"), ("match_0.4", "match_0.6"))
RESAMPLES = 2000
SEED = 20261202


def bootstrap_variant(directory, variant, manifest, fingerprint, weights, expected_ap):
    states = []
    for scene in manifest["scenes"]:
        with gzip.open(directory / "scenes" / f"{scene}.pkl.gz", "rb") as stream:
            record = pickle.load(stream)
        if record["fingerprint"] != fingerprint or record["scene"] != scene:
            raise ValueError(f"{scene}: unexpected run or scene identity")
        states.append(record["states"][variant][0])

    protocol = category_protocol(manifest["base_config"]["data"]["vocabulary"])

    def pooled_ap(counts):
        ap, ar = ap_matrix(states, protocol, weights=counts)
        return summarize(ap, ar, protocol)["ap"]

    point = pooled_ap(np.ones((1, len(states))))[0]
    np.testing.assert_allclose(point, expected_ap, atol=1e-12, rtol=0.0)
    # A weighted evaluation must agree with physically replicating the whole scans.
    first_draw = [state for state, count in zip(states, weights[0]) for _ in range(count)]
    actual, recall = ap_matrix(first_draw, protocol)
    direct = summarize(actual, recall, protocol)["ap"][0]
    draws = np.concatenate([pooled_ap(weights[i:i + 16]) for i in range(0, len(weights), 16)])
    np.testing.assert_allclose(draws[0], direct, atol=1e-12, rtol=0.0)
    if not np.isfinite(draws).all():
        raise ValueError(f"{variant}: at least one resample has no eligible ground truth")
    return draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="completed dataset directory of the sensitivity run")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    args = parser.parse_args()
    manifest_bytes = (args.directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    fingerprint = hashlib.sha256(manifest_bytes).hexdigest()
    groups = scene_groups(manifest["scenes"], group_by="room")
    rooms, room_for_scene = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(SEED)
    repeats = rng.multinomial(len(rooms), np.full(len(rooms), 1 / len(rooms)), size=RESAMPLES)
    weights = repeats[:, room_for_scene]
    with (args.directory / "metrics.csv").open(newline="") as stream:
        points = {row["variant"]: float(row["ap"]) for row in csv.DictReader(stream)}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {name: pool.submit(bootstrap_variant, args.directory, name, manifest, fingerprint, weights, points[name])
                for pair in CONTRASTS for name in pair}
        draws = {name: job.result() for name, job in jobs.items()}
    report = dict(dataset=manifest["dataset"], manifest_sha256=fingerprint, seed=SEED, resamples=RESAMPLES,
                  num_rooms=len(rooms), num_scenes=len(groups), score_units="AP percentage points",
                  procedure="Paired room bootstrap, percentile 95% intervals; classes without eligible GT omitted per draw",
                  contrasts=[])
    for low, high in CONTRASTS:
        deltas = 100 * (draws[high] - draws[low])
        report["contrasts"].append(dict(high=high, low=low, delta=100 * (points[high] - points[low]),
                                        ci95=np.percentile(deltas, [2.5, 97.5]).tolist()))
    (args.directory / "paired_ap.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
