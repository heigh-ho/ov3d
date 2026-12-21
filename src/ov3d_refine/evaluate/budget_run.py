"""Evaluate submitted Top-1 predictions from one or more soft-NMS methods."""
from __future__ import annotations

import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..config import load_config
from ..data.gt import load_gt
from ..predictions import read_output_task, read_partition, read_region_masks
from ..runtime.cache import atomic_write
from ..runtime.workers import worker_environment
from ..top1_calibration import calibrate, provenance
from .budget import evaluate_ranked_scene, summarize_budget
from .instance import category_protocol
from .run_eval import _validate_replica_geometry


def _completed_run(run_dir, joint):
    cfg = load_config(run_dir / "resolved_config.yaml")
    if (cfg["data"]["custom_classes"] is not None or cfg["inference"]["task"] not in ("instance-top1", "all")
            or not cfg["semantics"]["class_nms"] or cfg["semantics"]["top1_joint_nms"] != joint):
        raise ValueError(f"{run_dir}: expected benchmark Top-1 with class_nms=true and top1_joint_nms={joint}")
    scenes = (run_dir / "split_manifest.csv").read_text().splitlines()[1:]
    status = json.loads((run_dir / "status.json").read_text())
    if (not scenes or len(scenes) != len(set(scenes)) or status.get("error") or status["pending"]
            or status["failed"] or set(status["done"]) != set(scenes)):
        raise ValueError(f"{run_dir}: incomplete or invalid split")
    meta = json.loads((run_dir / "run_meta.json").read_text())
    detectors = [w["yoloe_provenance"] for w in meta["workers"].values()]
    if not detectors or any(w != detectors[0] for w in detectors):
        raise ValueError(f"{run_dir}: missing or inconsistent detector provenance across workers")
    return cfg, scenes, detectors[0]


def _comparison_settings(cfg):
    # Run output formats and file locations may differ without changing the ranked masks.
    return {"data": {k: v for k, v in cfg["data"].items() if k != "split_file"},
            "semantics": {k: v for k, v in cfg["semantics"].items() if k != "top1_joint_nms"},
            **{k: cfg[k] for k in ("models", "geometry", "instances", "layout", "views")}}


def read_top1(scene_dir, task=None):
    """Read the submitted Top-1 scores, labels and mask geometry in original row order."""
    point_to_leaf, num_leaves = read_partition(scene_dir / "partition.npz")
    path = scene_dir / "instance_predictions" / "instances.npz"
    with np.load(path, allow_pickle=False) as inst:
        actual = read_output_task(inst, path)
        if actual not in ("all", "instance-top1") or (task is not None and actual != task):
            raise ValueError(f"{path}: output task disagrees with resolved config")
        masks = read_region_masks(inst, path, point_to_leaf, num_leaves)
        return masks, inst["labels"], inst["scores"]


def _evaluate_scene(job):
    (scene, runs, prepared, vocabulary, scannetpp_classes, budgets, one_per_geometry_cluster,
     class_agnostic_nms_iou, include_complete, calibration) = job
    gt = load_gt(scene, prepared, vocabulary, scannetpp_instance_classes=scannetpp_classes)
    predictions = {}
    reference_masks = None
    for name, (directory, task) in runs.items():
        path = directory / "scenes" / scene
        masks, labels, scores = read_top1(path, task)
        frames = json.loads((path / "scene_info.json").read_text())["context"]["frame_ids"] if len(runs) > 1 else None
        if reference_masks is None:
            reference_masks, reference_frames = masks, frames
        else:
            if (reference_masks.num_leaves != masks.num_leaves
                    or not np.array_equal(reference_masks.point_to_leaf, masks.point_to_leaf)
                    or not np.array_equal(reference_masks.indptr, masks.indptr)
                    or not np.array_equal(reference_masks.leaves, masks.leaves)):
                raise ValueError(f"{scene}: proposal masks or row order differ in {name} run")
            if frames != reference_frames:
                raise ValueError(f"{scene}: input frames differ in {name} run")
        if vocabulary in ("replica51", "scannetpp100"):
            _validate_replica_geometry(path, scene, prepared, gt.num_vertices, vocabulary)
        predictions[name] = labels, scores
    if calibration is not None:
        # Rank both copies together so that even after hard NMS their budgeted prefixes have equal lengths.
        labels, scores = predictions["joint"]
        predictions = {"raw": (labels, scores), "calibrated": (labels, calibrate(labels, scores, *calibration))}
    if gt.num_vertices != reference_masks.num_vertices:
        raise ValueError(f"{scene}: vertex counts of predictions and GT differ")
    protocol = category_protocol(vocabulary, scannetpp_classes)
    result = evaluate_ranked_scene(gt.instance_ids(vocabulary), reference_masks, protocol,
                                   predictions, budgets, eval_mask=gt.eval_mask,
                                   one_per_geometry_cluster=one_per_geometry_cluster,
                                   class_agnostic_nms_iou=class_agnostic_nms_iou, include_complete=include_complete)
    return scene, result


def evaluate_nms_budgets(joint_run=None, fixed_run=None, out=None, *, independent_run=None, budgets=(50, 100, 300),
                         workers=1, prepared_root=None, one_per_geometry_cluster=False,
                         class_agnostic_nms_iou=None, include_complete=False, compare_top1_calibration=None):
    if joint_run is None and fixed_run is None and independent_run is None:
        raise ValueError("provide at least one of --joint-run, --fixed-run or --independent-run")
    if out is None:
        raise ValueError("an output path is required")
    budgets = tuple(budgets)
    if one_per_geometry_cluster and class_agnostic_nms_iou is not None:
        raise ValueError("one_per_geometry_cluster and class_agnostic_nms_iou are mutually exclusive")
    if class_agnostic_nms_iou is not None and not (0.0 < float(class_agnostic_nms_iou) <= 1.0):
        raise ValueError("class_agnostic_nms_iou must be in (0, 1]")
    if (not budgets and not include_complete) or any(type(k) is not int or k < 1 for k in budgets) or len(set(budgets)) != len(budgets):
        raise ValueError("budgets must be distinct positive integers")
    if workers < 1:
        raise ValueError("workers must be positive")
    runs = {}
    for name, directory, mode in (("joint", joint_run, True), ("fixed", fixed_run, False),
                                  ("independent", independent_run, "independent")):
        if directory is None:
            continue
        directory = Path(directory).resolve()
        cfg, run_scenes, run_detector = _completed_run(directory, mode)
        if not runs:
            reference_cfg, scenes, detector = cfg, run_scenes, run_detector
        elif detector != run_detector:
            raise ValueError(f"{name}: different detector weights, prompt embeddings or inference settings")
        elif set(scenes) != set(run_scenes) or _comparison_settings(reference_cfg) != _comparison_settings(cfg):
            raise ValueError(f"{name}: scene split or inference settings differ beyond Top-1 NMS")
        runs[name] = directory, cfg["inference"]["task"]
    prepared = Path(prepared_root or reference_cfg["paths"]["prepared_root"]).resolve()
    vocabulary = reference_cfg["data"]["vocabulary"]
    scannetpp_classes = reference_cfg["data"]["scannetpp_instance_classes"]
    calibration = calibration_info = None
    if compare_top1_calibration is not None:
        if set(runs) != {"joint"} or reference_cfg["semantics"]["top1_calibration_table"] is not None:
            raise ValueError("--compare-top1-calibration requires a single raw --joint-run")
        table = str(compare_top1_calibration).strip()
        if not table or table == "transductive":
            raise ValueError("--compare-top1-calibration requires builtin or a fitted JSON table")
        from ..pipeline import top1_class_factors

        settings = {**reference_cfg["semantics"], "top1_calibration_table": table}
        calibrated_cfg = {**reference_cfg, "semantics": settings}
        calibration = top1_class_factors(calibrated_cfg)
        calibration_info = provenance(calibrated_cfg)
    jobs = [(s, runs, prepared, vocabulary, scannetpp_classes, budgets, one_per_geometry_cluster,
             class_agnostic_nms_iou, include_complete, calibration)
            for s in scenes]
    if workers == 1:
        results = dict(map(_evaluate_scene, jobs))
    else:
        with worker_environment(1), ProcessPoolExecutor(min(workers, len(jobs)),
                                                       mp_context=mp.get_context("spawn")) as pool:
            results = dict(pool.map(_evaluate_scene, jobs))
    report = summarize_budget(results, category_protocol(vocabulary, scannetpp_classes))
    if vocabulary == "scannetpp100":
        report["scannetpp_instance_classes"] = scannetpp_classes
    if calibration is not None:
        report["top1_calibration"] = calibration_info
    if one_per_geometry_cluster:
        report["selection"] = ("Cluster all size-eligible masks across tiers by connected components at vertex "
                               "IoU >= 0.95 on the evaluation mesh. In each variant's eligible confidence ranking, "
                               "keep the first mask per cluster and truncate every ranking to the smallest count "
                               "or budget. Score ties follow original row order.")
    elif class_agnostic_nms_iou is not None:
        th = float(class_agnostic_nms_iou)
        report["class_agnostic_nms_iou"] = th
        report["selection"] = (f"Apply greedy class-agnostic hard NMS at vertex IoU >= {th:.2f} on each variant's "
                               "eligible confidence ranking (any class), keeping a mask iff its IoU with every "
                               "higher-ranked kept mask is strictly below the threshold. Score ties follow original row order.")
    if "joint" in runs and "fixed" in runs and (one_per_geometry_cluster or class_agnostic_nms_iou is not None):
        report["swapped_labels"] = ("For the joint/fixed pair, fix each anchor list's masks and order, replacing its labels by the "
                                    "other run's labels at those original rows. Keep every slot, even for "
                                    "non-instance or abstaining labels. Rematch from scratch.")
    report.update({f"{name}_run": str(directory) for name, (directory, _) in runs.items()})
    report.update(prepared_root=str(prepared), vocabulary=vocabulary, scenes=scenes, detector=detector)
    atomic_write(out, lambda f: f.write(json.dumps(report, allow_nan=False, separators=(",", ":")).encode()))
    return report
