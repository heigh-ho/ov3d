from __future__ import annotations

import json
import multiprocessing as mp
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ..config import INFERENCE_TASKS, expected_prediction_file, load_config
from ..data.gt import load_gt
from ..data.labels import SCANNETPP_TOOLBOX_COMMIT, get_class_splits, get_semantic_eval_ids, get_vocabulary
from ..data.prepared import prepared_asset
from .diagnostics import gt_majority_confusion, gt_majority_labels, merge_purity, partition_purity
from .instance import category_protocol, class_agnostic_protocol, instance_metrics, match_scene
from .scannetpp_submission import submission_labels
from .semantic import confusion, miou, multilabel_top1_confusion, scannetpp_official_top1_confusion
from ..predictions import (GLOBAL_HYPOTHESIS_LIMIT, RegionMasks, read_output_task, read_partition, read_region_masks,
                           require_final_top1_scores)
from ..runtime.workers import bounded_results, configure_worker, worker_environment


def _read_prediction_protocol(inst, path: Path, limit: int = GLOBAL_HYPOTHESIS_LIMIT) -> dict:
    """Require scalar metadata identifying the global hypothesis budget."""
    expected = {"hypothesis_limit": limit, "hypothesis_selection": "global_topk"}
    for key, value in expected.items():
        if key not in inst:
            break
        actual = np.asarray(inst[key])
        if actual.shape != () or actual.item() != value:
            break
        if isinstance(value, int) and actual.dtype.kind not in "iu":
            break
    else:
        return expected
    raise ValueError(f"{path}: predictions require scalar hypothesis_selection=global_topk "
                     f"and integer hypothesis_limit={limit}")


def load_scene_predictions(scene_dir: Path, task: str = "all") -> dict:
    """Load a scene's predictions; instance masks as RegionMasks over the partition's leaves."""
    if task not in INFERENCE_TASKS:
        raise ValueError(f"unknown inference task: {task}")
    out = {"output_task": task}
    point_to_leaf, num_leaves = read_partition(scene_dir / "partition.npz")
    out.update(point_to_leaf=point_to_leaf, num_leaves=num_leaves, num_vertices=len(point_to_leaf))
    if task in ("all", "semantic"):
        with np.load(scene_dir / "semantic_predictions.npz") as sem:
            recorded_task = read_output_task(sem, scene_dir / "semantic_predictions.npz")
            if recorded_task != task:
                raise ValueError(f"{scene_dir}: semantic archive belongs to output_task={recorded_task}, "
                                 f"expected {task}")
            labels = sem["labels"]
            if labels.dtype.kind not in "iu":
                raise ValueError(f"{scene_dir}: semantic labels must contain integer class IDs")
            out.update(sem_labels=labels, observed=sem["observed"],
                       source_level=sem["source_level"])
        if out["sem_labels"].shape != (out["num_vertices"],):
            raise ValueError(f"{scene_dir}: semantic labels do not match the partition")
    if task == "semantic":
        return out
    path = scene_dir / "instance_predictions" / "instances.npz"
    with np.load(path) as inst:
        recorded_task = read_output_task(inst, path)
        if recorded_task != task:
            raise ValueError(f"{path}: output_task must identify {task}")
        protocol = (_read_prediction_protocol(inst, path, 300 if task == "instance-top300" else 600)
                    if task != "instance-top1" else {"hypothesis_selection": "none", "hypothesis_limit": 0})
        missing = {"hyp_instance", "hyp_label", "hyp_score"} - set(inst.files)
        if missing:
            raise ValueError(f"{path}: missing global candidate arrays {sorted(missing)}")
        out.update(masks=read_region_masks(inst, path, point_to_leaf, num_leaves), labels=inst["labels"],
                   scores=inst["scores"], hyp_instance=inst["hyp_instance"], hyp_label=inst["hyp_label"],
                   hyp_score=inst["hyp_score"], prediction_protocol=protocol)
    return out


def _category_matches(cat_gt: np.ndarray, masks: RegionMasks, p: dict, protocol, *,
                      eval_mask: np.ndarray | None = None) -> dict:
    """Score Top-1 independently; Top-300/600 are prefixes of a shared global ranking."""
    task = p["output_task"]
    match_options = {"eval_mask": eval_mask}
    matches = {}
    labels, scores = np.asarray(p["labels"]), np.asarray(p["scores"])
    if task in ("all", "instance-top1"):
        if labels.shape != (len(masks),) or labels.dtype.kind not in "iu" or scores.shape != labels.shape:
            raise ValueError("Top-1 labels/scores must have one entry per spatial mask")
        if not np.isfinite(scores).all() or np.any(scores < 0):
            raise ValueError("Top-1 scores must be finite and nonnegative")
        valid = labels >= 0
        matches["category"] = match_scene(cat_gt, masks, labels[valid], scores[valid], protocol,
                                           mask_indices=np.flatnonzero(valid), **match_options)
        matches["constant"] = match_scene(cat_gt, masks, labels[valid], np.ones(int(valid.sum())), protocol,
                                           mask_indices=np.flatnonzero(valid), **match_options)
    if task == "instance-top1":
        return matches
    indices, hyp_labels, hyp_scores = (np.asarray(p[key]) for key in ("hyp_instance", "hyp_label", "hyp_score"))
    if indices.ndim != 1 or indices.dtype.kind not in "iu" or hyp_labels.dtype.kind not in "iu" or \
            hyp_labels.shape != indices.shape or hyp_scores.shape != indices.shape:
        raise ValueError("global hypotheses must have matching 1-D integer mask/class indices and scores")
    limit = 300 if task == "instance-top300" else GLOBAL_HYPOTHESIS_LIMIT
    if len(indices) > limit:
        raise ValueError(f"global hypotheses must contain at most {limit} predictions per scene")
    if indices.size and (indices.min() < 0 or indices.max() >= len(masks)):
        raise ValueError("global hypotheses contain an out-of-range spatial mask index")
    if not np.isin(hyp_labels, protocol.class_ids).all():
        raise ValueError("global hypotheses must use only the evaluated instance classes")
    if not np.isfinite(hyp_scores).all() or np.any(hyp_scores < 0) or np.any(hyp_scores[1:] > hyp_scores[:-1]):
        raise ValueError("global hypotheses must be sorted by descending finite nonnegative score")
    if len(np.unique(np.stack((indices, hyp_labels), axis=1), axis=0)) != len(indices):
        raise ValueError("global hypotheses contain duplicate mask/class pairs")
    budgets = (300, 600) if task == "all" else (limit,)
    for k in budgets:
        # Select the fixed list before replacing its scores; constant confidence
        # changes only the evaluator input, not the ranking used for selection.
        matches[f"top{k}"] = match_scene(cat_gt, masks, hyp_labels[:k], hyp_scores[:k], protocol,
                                                mask_indices=indices[:k], **match_options)
        matches[f"top{k}_constant"] = match_scene(
            cat_gt, masks, hyp_labels[:k], np.ones(len(hyp_labels[:k])), protocol,
            mask_indices=indices[:k], **match_options)
    return matches


def _agnostic_protocols(vocabulary: str, scannetpp_classes: int) -> dict:
    names = [vocabulary] if vocabulary in ("replica51", "scannetpp100") else ["scannet20", vocabulary]
    return {name: class_agnostic_protocol(name, scannetpp_classes) for name in names}


def _validate_replica_geometry(prediction_dir: Path, scene: str, prepared_root: str | Path,
                               num_vertices: int, vocabulary: str = "replica51") -> None:
    from ..data.scannet import geometry_identity

    info_path = prediction_dir / "scene_info.json"
    if not info_path.is_file():
        raise ValueError(f"{scene}: {vocabulary} evaluation requires scene_info.json with a geometry signature; "
                         "rerun inference using the original evaluation mesh")
    info = json.loads(info_path.read_text())
    recorded = info.get("context", {}).get("geometry", {})
    if not isinstance(recorded, dict) or not recorded.get("sha256") or "num_vertices" not in recorded:
        raise ValueError(f"{scene}: missing {vocabulary} geometry signature in {info_path}; rerun inference")
    mesh_path = prepared_asset(prepared_root, scene, "mesh.ply")
    actual = geometry_identity(mesh_path)
    if recorded["sha256"] != actual["sha256"]:
        raise ValueError(f"{scene}: geometry signature mismatch; predictions and GT must use the same "
                         "evaluation-bundle mesh in its original vertex order")
    if recorded["num_vertices"] != num_vertices or actual["num_vertices"] != num_vertices:
        raise ValueError(f"{scene}: geometry/GT vertex count mismatch: recorded={recorded['num_vertices']}, "
                         f"mesh={actual['num_vertices']}, GT={num_vertices}")


@contextmanager
def _submission_export(destination: Path | None):
    """Publish the complete prediction directory only after all scenes succeed."""
    if destination is None:
        yield None
        return
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError(f"{destination}: submission output must be a new or empty directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".scannetpp-top1-") as staging:
        yield Path(staging)
        Path(staging).replace(destination)


def _evaluate_scene(job: tuple) -> dict:
    run_dir, scene, prepared_root, vocabulary, task, submission_dir, scannetpp_classes = job
    scene_dir = run_dir / "scenes" / scene
    class_ids, _ = get_vocabulary(vocabulary)
    p = load_scene_predictions(scene_dir, task)
    gt = load_gt(scene, prepared_root, vocabulary, scannetpp_instance_classes=scannetpp_classes)
    if gt.num_vertices != p["num_vertices"]:
        raise ValueError(f"{scene}: vertex count mismatch {gt.num_vertices} vs {p['num_vertices']}")
    if vocabulary in ("replica51", "scannetpp100"):
        _validate_replica_geometry(scene_dir, scene, prepared_root, gt.num_vertices, vocabulary)
    keep = gt.eval_mask if gt.eval_mask is not None else np.ones(gt.num_vertices, bool)
    semantic_gt, instance_gt = gt.semantic.copy(), gt.instance.copy()
    semantic_gt[~keep], instance_gt[~keep] = -1, 0
    purity = partition_purity(p["point_to_leaf"], semantic_gt, instance_gt, p["num_leaves"])
    metrics = {"num_leaves": p["num_leaves"], "purity": purity}
    out = {"scene": scene, "purity": purity, "metrics": metrics, "gt_provenance": gt.provenance}
    if task in ("all", "semantic"):
        if gt.semantic_multilabel is not None:
            conf = multilabel_top1_confusion(gt.semantic_multilabel[keep], p["sem_labels"][keep], class_ids)
            oracle = gt_majority_labels(p["point_to_leaf"], semantic_gt)
            gtmaj = multilabel_top1_confusion(gt.semantic_multilabel[keep], oracle[keep], class_ids)
        else:
            conf = confusion(semantic_gt, p["sem_labels"], class_ids)
            gtmaj = gt_majority_confusion(p["point_to_leaf"], semantic_gt, class_ids)
        sem_scene = miou(conf, class_ids, eval_class_ids=get_semantic_eval_ids(vocabulary))
        metrics.update(miou=sem_scene["miou"], abstain_fraction=sem_scene["abstain_fraction"])
        out.update(confusion=conf, gt_majority=gtmaj)
        if vocabulary == "scannetpp100":
            dense = submission_labels(p["sem_labels"], prepared_asset(prepared_root, scene, "mesh.ply"))
            official = scannetpp_official_top1_confusion(gt.semantic_multilabel, dense, eval_mask=keep)
            out["confusion_official"] = official
            metrics["miou_official"] = miou(official, class_ids)["miou"]
            metrics["num_filled_vertices"] = int(np.count_nonzero(p["sem_labels"] == -1))
            if submission_dir is not None:
                np.savetxt(submission_dir / f"{scene}.txt", dense, fmt="%d")
    if task != "semantic":
        cat = category_protocol(vocabulary, scannetpp_classes)
        out.update(_category_matches(gt.instance_ids(vocabulary), p["masks"], p, cat, eval_mask=keep))
        metrics["num_instances"] = int(len(p["masks"]))
        if task in ("all", "instance-top1"):
            valid = p["labels"] >= 0
            metrics.update(invalid_instances=int((~valid).sum()), num_top1_predictions=int(valid.sum()))
        for k in ((300, 600) if task == "all" else (300,) if task == "instance-top300" else
                  (600,) if task == "instance-top600" else ()):
            metrics[f"num_top{k}_predictions"] = min(k, len(p["hyp_label"]))
        if task in ("all", "instance-top1"):
            out["agnostic"] = {
                k: match_scene(gt.instance_ids(prot.vocabulary), p["masks"],
                               np.ones(len(p["masks"]), np.int64), np.ones(len(p["masks"]), np.float64), prot,
                               eval_mask=keep)
                for k, prot in _agnostic_protocols(vocabulary, scannetpp_classes).items()}
    (scene_dir / "metrics.json").write_text(json.dumps(_clean(metrics), indent=1))
    return out


def evaluate_run(run_dir: Path, prepared_root: str | Path, vocabulary: str,
                 workers: int = 1, threads_per_worker: int = 1, task: str | None = None,
                 scannetpp_submission_dir: str | Path | None = None) -> dict:
    if workers < 1 or threads_per_worker < 1:
        raise ValueError("workers and threads_per_worker must be >= 1")
    run_dir = Path(run_dir)
    require_final_top1_scores(run_dir)
    resolved = run_dir / "resolved_config.yaml"
    scannetpp_classes = 84
    if task is None or (vocabulary == "scannetpp100" and resolved.is_file()):
        cfg = load_config(resolved)
        if task is None:
            task = cfg["inference"]["task"]
        if task != "semantic":
            scannetpp_classes = cfg["data"]["scannetpp_instance_classes"]
    if task not in INFERENCE_TASKS:
        raise ValueError(f"unknown inference task: {task}")
    if scannetpp_submission_dir is not None and (vocabulary != "scannetpp100" or task not in ("all", "semantic")):
        raise ValueError("ScanNet++ semantic submission export requires scannetpp100 and an all or semantic run")
    marker = expected_prediction_file({"inference": {"task": task}})
    scenes = sorted(p.name for p in (run_dir / "scenes").iterdir() if (p / marker).exists())
    if not scenes:
        raise ValueError(f"{run_dir}: no scene predictions to evaluate")
    class_ids, _ = get_vocabulary(vocabulary)
    splits = get_class_splits(vocabulary)
    rows = {}

    def collect(results):
        for result in results:
            rows[result["scene"]] = result
            print(f"[evaluate {len(rows)}/{len(scenes)}] {result['scene']} ok", flush=True)

    destination = Path(scannetpp_submission_dir) if scannetpp_submission_dir is not None else None
    with _submission_export(destination) as submission_dir:
        jobs = [(run_dir, s, prepared_root, vocabulary, task, submission_dir, scannetpp_classes) for s in scenes]
        if workers == 1:
            collect(map(_evaluate_scene, jobs))
        else:
            n = min(workers, len(scenes))
            with worker_environment(threads_per_worker), ProcessPoolExecutor(
                    max_workers=n, mp_context=mp.get_context("spawn"), initializer=configure_worker,
                    initargs=(threads_per_worker,)) as pool:
                results = bounded_results(pool, _evaluate_scene, jobs, n)
                try:
                    collect(results)
                finally:
                    results.close()

    rows = {s: rows[s] for s in scenes}
    out = {
        "run_dir": str(run_dir), "num_scenes": len(scenes), "scenes": scenes, "vocabulary": vocabulary,
        "inference_task": task,
        "diagnostics": {"partition_purity": merge_purity([r["purity"] for r in rows.values()])},
        "per_scene": {s: r["metrics"] for s, r in rows.items()},
    }
    agg = run_dir / "aggregate"
    agg.mkdir(exist_ok=True)
    if task in ("all", "semantic"):
        confs = {s: r["confusion"] for s, r in rows.items()}
        evaluated_ids = get_semantic_eval_ids(vocabulary)
        sem = miou(sum(confs.values()), class_ids, splits, eval_class_ids=evaluated_ids)
        sem_gtmaj = miou(sum(r["gt_majority"] for r in rows.values()), class_ids, splits,
                         eval_class_ids=evaluated_ids)
        extra_confusions = {}
        if vocabulary == "scannet200":
            sem.update(protocol="scannet200_validation_with_abstention", eligible_class_ids=evaluated_ids.tolist())
        if vocabulary == "scannetpp100":
            sem.update(protocol="scannetpp_top1_multilabel_with_abstention", top_k=1,
                       toolbox_commit=SCANNETPP_TOOLBOX_COMMIT, anonymized_vertices_excluded=True)
            official_confs = np.stack([rows[s]["confusion_official"] for s in scenes])
            extra_confusions["confusion_official"] = official_confs
            official = miou(official_confs.sum(axis=0), class_ids)
            official.update(protocol="scannetpp_official_semantic_top1", top_k=1,
                            toolbox_commit=SCANNETPP_TOOLBOX_COMMIT, anonymized_vertices_excluded=True,
                            num_classes_configured=len(class_ids), completion="nearest_labelled_mesh_vertex",
                            completion_distance="euclidean_xyz", completion_tie_break="lowest_vertex_index",
                            all_abstain_class_id=0, num_filled_vertices_scope="all_input_vertices",
                            num_filled_vertices=sum(r["metrics"]["num_filled_vertices"] for r in rows.values()))
            out["semantic_official"] = official
            (agg / "semantic_official_metrics.json").write_text(json.dumps(_clean(official), indent=1))
        sem["num_classes_configured"] = len(class_ids)
        out["semantic"] = sem
        out["diagnostics"]["gt_majority_semantic"] = {
            k: sem_gtmaj[k] for k in sem_gtmaj if not k.startswith("per_class")}
        (agg / "semantic_metrics.json").write_text(json.dumps(_clean(sem), indent=1))
        np.savez_compressed(agg / "per_scene_confusion.npz", scenes=np.array(scenes),
                            confusion=np.stack([confs[s] for s in scenes]),
                            class_ids=class_ids, vocabulary=np.asarray(vocabulary), **extra_confusions)
    if task != "semantic":
        cat = category_protocol(vocabulary, scannetpp_classes)
        strategies = (["top1", "top300", "top600"] if task == "all" else [task.removeprefix("instance-")])
        instance_report = {"main_result": "top1" if task == "all" else strategies[0]}
        for strategy in strategies:
            budget = None if strategy == "top1" else int(strategy[3:])
            for constant in (False, True):
                row_key = ("constant" if constant else "category") if strategy == "top1" else \
                    strategy + ("_constant" if constant else "")
                metrics = instance_metrics({s: r[row_key] for s, r in rows.items()}, cat, splits)
                metrics.update(num_classes_configured=len(cat.class_ids),
                               prediction_strategy="top1" if budget is None else f"global_top{budget}",
                               max_predictions_per_scene=budget, confidence="constant_1" if constant else "ranked")
                output_key = "instance_category" + ("" if strategy == "top1" else f"_{strategy}") + \
                    ("_constant_score" if constant else "")
                out[output_key] = metrics
                instance_report[strategy + ("_constant_score" if constant else "")] = metrics
        (agg / "instance_metrics.json").write_text(json.dumps(_clean(instance_report), indent=1))
        if task in ("all", "instance-top1"):
            agnostic = {k: instance_metrics({s: r["agnostic"][k] for s, r in rows.items()}, prot)
                        for k, prot in _agnostic_protocols(vocabulary, scannetpp_classes).items()}
            out["class_agnostic"] = agnostic
            (agg / "class_agnostic_metrics.json").write_text(json.dumps(_clean(agnostic), indent=1))
    if vocabulary == "scannetpp100":
        out["ground_truth_provenance"] = {scene: row["gt_provenance"] for scene, row in rows.items()}
        (agg / "ground_truth_provenance.json").write_text(json.dumps(out["ground_truth_provenance"], indent=1))
    (agg / "diagnostics.json").write_text(json.dumps(_clean(out["diagnostics"]), indent=1))
    (agg / "summary.json").write_text(json.dumps(_clean(headline(out)), indent=1))
    return out


def read_accuracy_summary(run_dir: Path, vocabulary: str) -> dict:
    """Read a run for a comparison, rescoring pre-validation-list summaries from their saved counts."""
    agg = run_dir / "aggregate"
    summary = json.loads((agg / "summary.json").read_text())
    if vocabulary != "scannet200" or "miou" not in summary:
        return summary
    eligible = get_semantic_eval_ids(vocabulary)
    if summary.get("semantic_num_classes_eligible") == len(eligible):
        return summary
    ids, _ = get_vocabulary(vocabulary)
    with np.load(agg / "per_scene_confusion.npz", allow_pickle=False) as archive:
        if str(archive["vocabulary"].item()) != vocabulary or not np.array_equal(archive["class_ids"], ids):
            raise ValueError(f"{agg}: saved confusion vocabulary differs from {vocabulary}")
        counts = archive["confusion"]
        if counts.shape != (summary["num_scenes"], len(ids), len(ids) + 1):
            raise ValueError(f"{agg}: saved confusion has the wrong number of scenes or classes")
        pooled = counts.sum(axis=0)
    scores = miou(pooled, ids, get_class_splits(vocabulary), eval_class_ids=eligible)
    summary.update({k: scores[k] for k in ("miou", "miou_head", "miou_common", "miou_tail")})
    summary.update(semantic_num_classes_eligible=len(eligible), semantic_num_classes_evaluated=scores["num_classes"])
    # A GT-majority oracle only predicts labels present in its GT. Its old mean
    # therefore carries over on validation. A custom split containing excluded GT needs re-evaluation.
    if pooled[~np.isin(ids, eligible)].any():
        summary.pop("gt_majority_miou", None)
    return summary


def headline(ev: dict) -> dict:
    task = ev["inference_task"]
    h = {"num_scenes": ev["num_scenes"]}
    if task != "all":
        h["inference_task"] = task
    sem = ev.get("semantic")
    if sem is not None:
        h.update(miou=sem["miou"], miou_head=sem.get("miou_head"), miou_common=sem.get("miou_common"),
                 miou_tail=sem.get("miou_tail"), abstain_fraction=sem["abstain_fraction"])
        if ev.get("vocabulary") == "scannet200":
            h.update(semantic_num_classes_eligible=len(sem["eligible_class_ids"]),
                     semantic_num_classes_evaluated=sem["num_classes"])
    if "semantic_official" in ev:
        h["miou_official"] = ev["semantic_official"]["miou"]
    primary_key = "instance_category" + (f"_{task.removeprefix('instance-')}"
                                        if task in ("instance-top300", "instance-top600") else "")
    ic, icc = ev.get(primary_key), ev.get(primary_key + "_constant_score")
    if ic is not None:
        h.update(ap=ic["ap"], ap50=ic["ap50"], ap25=ic["ap25"], ap_head=ic.get("ap_head"),
                 ap_common=ic.get("ap_common"), ap_tail=ic.get("ap_tail"))
        if icc is not None:
            h.update(ap_const=icc["ap"], ap50_const=icc["ap50"], ap25_const=icc["ap25"])
    pur = ev["diagnostics"]["partition_purity"]
    h.update(inst_majority_error=pur["instance"]["majority_error"],
             sem_majority_error=pur["semantic"]["majority_error"])
    if "gt_majority_semantic" in ev["diagnostics"]:
        h["gt_majority_miou"] = ev["diagnostics"]["gt_majority_semantic"]["miou"]
    for k in (300, 600):
        metrics = ev.get(f"instance_category_top{k}")
        if metrics is not None:
            h.update({f"{name}_top{k}": metrics[name] for name in ("ap", "ap50", "ap25")})
            constant_metrics = ev[f"instance_category_top{k}_constant_score"]
            h.update({f"{name}_top{k}_const": constant_metrics[name] for name in ("ap", "ap50", "ap25")})
    agnostic = ev.get("class_agnostic", {})
    if ev.get("vocabulary") in ("replica51", "scannetpp100"):
        if ev["vocabulary"] in agnostic:
            agn = agnostic[ev["vocabulary"]]
            prefix = f"agn{ic['num_classes_configured']}"
            h.update({f"{prefix}_ap": agn["ap"], f"{prefix}_ap50": agn["ap50"],
                      f"{prefix}_ap25": agn["ap25"], f"{prefix}_ar": agn.get("ar")})
        if sem is not None:
            h.update(semantic_num_classes=sem["num_classes_configured"],
                     semantic_num_classes_evaluated=sem["num_classes"])
        if ic is not None:
            h.update(instance_num_classes=ic["num_classes_configured"],
                     instance_num_classes_evaluated=ic["num_classes"])
    else:
        if "scannet20" in agnostic:
            a20 = agnostic["scannet20"]
            h.update(agn20_ap=a20["ap"], agn20_ap50=a20["ap50"], agn20_ap25=a20["ap25"], agn20_ar=a20.get("ar"))
        if "scannet200" in agnostic:
            a200 = agnostic["scannet200"]
            h.update(agn200_ap=a200["ap"], agn200_ap50=a200["ap50"],
                     agn200_ap25=a200["ap25"], agn200_ar=a200.get("ar"))
    return h


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x
