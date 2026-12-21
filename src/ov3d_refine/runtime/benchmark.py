from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np


STAGE_PARENTS = {
    f"{parent}.{name}": parent
    for parent, names in {
        "proposal_generation": (
            "inputs", "sai3d", "seeds", "refine_seeds", "lifting", "refine_lifts",
            "assembly", "completion",
        ),
        "semantic_scoring": (
            "region_evidence", "size_prior", "context_prior", "object_context", "pooling",
            "mask_quality", "size_ranking", "region_labels",
            "hypotheses", "ranking",
        ),
        "nms": ("overlap_build", "allclass", "top1"),
    }.items()
    for name in names
}
STAGE_PARENTS.update(dict.fromkeys(
    ("proposal_generation", "semantic_scoring", "nms", "vertex_fusion", "output_assembly"), "post_frame_total"))
# The region overlap is built concurrently with the class evidence, inside the semantic_scoring interval. The children of
# proposal_generation and semantic_scoring run as concurrent chunks, so they can sum to more than their parent; so can
# the phases of post_frame_total (a wall interval): the semantic labels' last stages overlap the instance labels'.
STAGE_PARENTS["nms.overlap_build"] = "semantic_scoring"


def _duration(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite nonnegative number")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return number


def _statistics(values: list[float]) -> dict:
    times = np.asarray(values, dtype=np.float64)
    return {"n": len(values), "mean": float(times.mean()), "median": float(np.median(times)),
            "p90": float(np.percentile(times, 90)), "p95": float(np.percentile(times, 95)),
            "max": float(times.max())}


def gpu_peak_memory(device: str) -> dict[str, int]:
    """Selected device's PyTorch allocator peaks since its last peak-stat reset, in bytes."""
    import torch

    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)}


def summarize_records(records: Sequence[dict]) -> dict:
    if not records:
        raise ValueError("benchmark contains no measured records")
    wall_times = []
    stages: dict[str, list[float]] = {}
    memory: dict[str, list[float]] = {}
    for record in records:
        wall_times.append(_duration(record["wall_time"], "wall_time"))
        for name, value in record.get("stage_times", {}).items():
            stages.setdefault(name, []).append(_duration(value, f"stage_times.{name}"))
        for name, value in record.get("gpu_memory", {}).items():
            memory.setdefault(name, []).append(_duration(value, f"gpu_memory.{name}"))
    summary = {**_statistics(wall_times),
               "stage_times": {name: _statistics(values) for name, values in sorted(stages.items())}}
    if memory:
        summary["gpu_memory"] = {name: _statistics(values) for name, values in sorted(memory.items())}
    return summary


def summarize_total(elapsed: float, scene_runs: int) -> dict:
    """Total-only timing: wall time over all timed scene runs and its mean per scene run."""
    if scene_runs < 1:
        raise ValueError("benchmark contains no measured scene runs")
    elapsed = _duration(elapsed, "total_elapsed_s")
    return {"scene_runs": scene_runs, "total_elapsed_s": elapsed, "mean_per_scene_s": elapsed / scene_runs}


def task_order(tasks: Sequence[str], trial: int) -> list[str]:
    """Rotate the first task between scene/repeat trials to spread ordering effects."""
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("benchmark tasks must be nonempty and distinct")
    start = trial % len(tasks)
    return [*tasks[start:], *tasks[:start]]


def output_signature(result: dict, task: str) -> dict:
    """Bitwise signatures of the requested prediction, including its spatial mask representation.

    A complete run can be signed for any single task. This makes Top-300 the prefix of the
    reference's Top-600, and compares the partition and regions without materializing dense masks.
    Call outside the timed interval.
    """
    from ..config import INFERENCE_TASKS

    if task not in INFERENCE_TASKS:
        raise ValueError(f"unknown inference task: {task}")
    fields = {"point_to_leaf": result["point_to_leaf"], "observed": result["observed"]}
    if task in ("all", "semantic"):
        fields.update({key: result[key] for key in ("sem_labels", "sem_scores", "sem_source_level")})
    if task != "semantic":
        fields.update(region_indptr=result["regions"].indptr, region_leaves=result["regions"].leaves)
    if task in ("all", "instance-top1"):
        fields.update({key: result[key] for key in ("labels", "scores")})
    if task in ("all", "instance-top300", "instance-top600"):
        limit = 300 if task == "instance-top300" else 600
        fields.update({key: result[key][:limit] for key in ("hyp_instance", "hyp_label", "hyp_score")})
    signatures = {}
    for key, value in fields.items():
        array = np.ascontiguousarray(value)
        signatures[key] = {"shape": list(array.shape), "dtype": array.dtype.str,
                           "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    return signatures


def compare_task_records(records: Sequence[dict], tasks: Sequence[str]) -> dict:
    """Compare matched scene/repeat trials against the complete-output task."""
    if "all" not in tasks:
        return {}
    indexed = {}
    for record in records:
        key = record["task"], record["scene"], record["repeat"]
        if key in indexed:
            raise ValueError(f"duplicate benchmark trial: {key}")
        indexed[key] = _duration(record["wall_time"], "wall_time")
    baseline = {(scene, repeat): elapsed for (task, scene, repeat), elapsed in indexed.items() if task == "all"}
    out = {}
    for task in tasks:
        values = {(scene, repeat): elapsed for (name, scene, repeat), elapsed in indexed.items() if name == task}
        if not baseline or values.keys() != baseline.keys():
            raise ValueError(f"benchmark task {task} does not have the same scene/repeat trials as all")
        base_times = [baseline[key] for key in baseline]
        task_times = [values[key] for key in baseline]
        base_mean, task_mean = float(np.mean(base_times)), float(np.mean(task_times))
        out[task] = {"baseline": "all", "paired_trials": len(baseline),
                     "latency_reduction_pct": 100 * (1 - task_mean / base_mean) if base_mean > 0 else None,
                     "speedup": base_mean / task_mean if task_mean > 0 else None,
                     "paired_time_saved_s": _statistics([b - t for b, t in zip(base_times, task_times)])}
    return out
