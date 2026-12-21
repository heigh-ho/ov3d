from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from ov3d_refine.config import DATASETS, apply_overrides, config_hash, load_config
from ov3d_refine.evaluate.run_eval import read_accuracy_summary
from ov3d_refine.runtime.batch import device_slots

VARIANTS = {
    "full": [],
    # The packaged calibration tables use the configured prompts and mean head posteriors, so variants
    # that change either run without calibration.
    "names": ["models.prompts=names", "models.class_calibration=none"],
    "one2one_posteriors": ["models.posterior_heads=one2one", "models.class_calibration=none"],
    # Consensus ablation: rank the raw SAI3D segments and hierarchy (I union H) and disable lifts.
    "no_consensus": ["instances.consensus.enabled=false", "instances.consensus.complete_unobserved=false"],
    # One raw block each of final segments, hierarchy and lifts. Keep completion and scoring.
    "no_refinement": ["instances.consensus.refine=false"],
    "no_context": ["semantics.room_context=false"],
    "no_size_prior": ["semantics.size_strength=0"],
    "no_iou_weight": ["semantics.iou_weight=false"],
    "linear_iou_weight": ["semantics.iou_weight=linear"],
    "uniform_iou_pooling": ["semantics.iou_weight=false", "semantics.iou_mass_power=2"],
    "uniform_iou_mass": ["semantics.iou_weight=true", "semantics.iou_mass_power=0"],
    "linear_iou_pooling": ["semantics.iou_weight=linear", "semantics.iou_mass_power=2"],
    "linear_iou_mass": ["semantics.iou_weight=true", "semantics.iou_mass_power=1"],
    "confidence_only_owner": ["views.owner_area_power=0"],
    "no_leaf_evidence": ["semantics.leaf_evidence=false"],
    "no_neighbor_vote": ["semantics.neighbor_strength=0"],
    "no_semantic_agreement": ["semantics.semantic_agreement=false"],
    "no_joint_nms": ["semantics.top1_joint_nms=false"],
    "independent_nms": ["semantics.top1_joint_nms=independent"],
    # The lifted proposals with their consensus weight in the Top-1 and all-class ranking.
    "consensus_lift_rank_weight": ["semantics.lift_rank_weight=null"],
    "no_nms": ["semantics.class_nms=false"],
    "no_rank": ["semantics.rank_weight=false"],
    "no_layout": ["layout.enabled=false"],
    "no_mask_quality": ["semantics.mask_quality=false"],
    # Proposal sources: independently remove intermediate hierarchy seeds and direct 2-D mask lifting.
    # The final SAI3D instances, refinement, completion and scoring stay configured alike.
    "no_hierarchy": ["instances.consensus.hierarchy=false"],
    "no_lift": ["instances.consensus.lift=false"],
    "no_hierarchy_no_lift": ["instances.consensus.hierarchy=false", "instances.consensus.lift=false"],
    # Scene reasoning: object context and the labelling by lifted regions.
    # Evidence pooling acts on object-context decisions, so it is disabled too (config validation).
    "no_object_context": ["semantics.object_context=0", "semantics.pool_strength=0"],
    "no_lift_labels": ["semantics.lift_labels=false"],
    "no_calibration": ["models.class_calibration=none"],
    "no_pooling": ["semantics.pool_strength=0"],
    "no_size_rank": ["semantics.top1_size_power=0"],
    # Geometric completion of the proposals over unobserved leaves.
    "no_completion": ["instances.consensus.complete_unobserved=false"],
    "no_depth_gate": ["views.mask_depth_gate_m=0.0"],
    "no_subordinate_prior": ["semantics.subordinate_prior=1.0"],
    # Ceiling layout role only for downward-facing leaves within 0.4 m of the scene top (base.yaml: 0.8 m).
    "ceiling_tol_0_4": ["layout.ceiling_tol_m=0.4"],
    # Multi-view reliability of the evidence: the arithmetic mean of the views' posteriors, every view weighted
    # alike whatever share of the region it shows, and the consensus IoU as it is however few views match.
    "no_power_mean": ["semantics.power_mean=false"],
    "no_view_share": ["semantics.view_share_power=0.0"],
    "no_quality_shrinkage": ["semantics.quality_shrink=false"],
    "no_view_reliability": ["semantics.power_mean=false", "semantics.view_share_power=0.0",
                            "semantics.quality_shrink=false"],
    # Safe geometric connected-component splitting of over-merged SAI3D instances.
    "no_geom_cc": ["instances.sai3d.geom_cc=false"],
    # Instance ranking refinements: asymmetric containment Soft-NMS, Bayes L1 class concentration, geometric
    # scene-context ranking consensus, and semantic-agreement floor.
    "no_contain_nms": ["semantics.nms_contain_alpha=0.0"],
    "no_class_conc": ["semantics.class_conc_power=0.0"],
    "no_context_score": ["semantics.context_score=false"],
    "sem_agree_floor_0_5": ["semantics.sem_agree_floor=0.5"],
    # Class presence verification of the semantic labels against the scene's pre-NMS region scores.
    "no_class_presence": ["semantics.class_presence=0.0"],
    # Non-destructive consensus expansion: retain pre-expansion hierarchy seeds and bounded-IoU lifts.
    "no_preserve_expanded": ["instances.consensus.preserve_expanded_seeds=false",
                             "instances.consensus.preserve_expanded_lifts_max_iou=0.0"],
    # Class-presence verification concentration exponent.
    "no_presence_conc_power": ["semantics.presence_conc_power=null"],
    # Unobserved leaf semantic recovery: geometric layout fallback and safe-geometry host completion.
    "no_unobserved_semantic": ["layout.unobserved_fallback=false", "semantics.complete_unobserved=false"],
}
MANIFEST = "ablation_manifest.json"
REFINEMENT_PAIRS = (("full", "no_refinement"),)
PROPOSAL_SOURCE_PAIRS = (("full", "no_hierarchy", "hierarchy"), ("full", "no_lift", "lift"),
                         ("no_lift", "no_hierarchy_no_lift", "hierarchy"),
                         ("no_hierarchy", "no_hierarchy_no_lift", "lift"))


def _integer(raw: str, minimum: int) -> int:
    value = int(raw)
    if value < minimum:
        raise argparse.ArgumentTypeError(f"must be >= {minimum}")
    return value


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run accuracy ablations and collect evaluation results.")
    result.add_argument("--variants", help="comma-separated variant names (default: all)")
    result.add_argument("--config", default="configs/base.yaml")
    result.add_argument("--dataset", choices=DATASETS, help="dataset to use (default: configuration's selection)")
    result.add_argument("--override", action="append", default=[], help="common key=value, applied before variant overrides")
    result.add_argument("--split")
    result.add_argument("--limit-scenes", type=lambda raw: _integer(raw, 0), default=0)
    result.add_argument("--device", help="inference device (default: models.device); --devices takes precedence")
    result.add_argument("--devices", help="inference devices, e.g. 0,1 or cuda:0,cuda:1; overrides --device")
    result.add_argument("--workers-per-device", type=lambda raw: _integer(raw, 1), default=1,
                        help="resident inference processes per device (default: 1)")
    result.add_argument("--threads-per-worker", type=lambda raw: _integer(raw, 0), default=0,
                        help="CPU threads per inference process (0 = size thread pools automatically)")
    result.add_argument("--eval-workers", type=lambda raw: _integer(raw, 1), default=1)
    result.add_argument("--out", required=True)
    mode = result.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print commands without writing files or running models")
    mode.add_argument("--collect-only", action="store_true",
                      help="refresh summaries from the existing manifest and results without running inference or evaluation")
    return result


def _path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else REPO_ROOT / path


def _variants(raw: str | None) -> list[str]:
    names = list(VARIANTS) if raw is None else [name.strip() for name in raw.split(",")]
    if not names or any(name not in VARIANTS for name in names):
        raise ValueError(f"--variants must select from {', '.join(VARIANTS)}")
    if len(names) != len(set(names)):
        raise ValueError("--variants contains duplicate names")
    return names


def _scenes(split: str, limit: int) -> list[str]:
    from ov3d_refine.cli import _read_split

    scenes = _read_split(split)
    scenes = scenes[:limit or None]
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError("the selected split must contain distinct scenes and must not be empty")
    return scenes


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path):
    return json.loads(path.read_text())


def _write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _config_content(cfg: dict) -> dict:
    content = copy.deepcopy({key: value for key, value in cfg.items() if key != "_meta"})
    if isinstance(content.get("semantics"), dict):
        content["semantics"].setdefault("iou_mass_power", None)
    if isinstance(content.get("models"), dict):  # as config_hash: earlier manifests have neither entry
        content["models"].setdefault("cpu_precision", "float32")
        content["models"].pop("cpu_kernels", None)
    return content


def _config_structure(cfg: dict) -> dict:
    return {key: _config_structure(value) if isinstance(value, dict) else None
            for key, value in cfg.items() if key != "_meta"}


def _validate_manifest_compatibility(previous: dict | None, cfg: dict | None = None) -> None:
    if previous is None:
        return
    entries = previous.get("variants", {})
    # Collection checks the archived configs against each other. New software defaults
    # need only agree with the manifest when resuming inference.
    archived = next(iter(entries.values()), {}).get("resolved_config", {})
    structure = _config_structure(_config_content(cfg if cfg is not None else archived))
    if not entries or any(name not in VARIANTS or _config_structure(_config_content(entry.get("resolved_config", {}))) != structure
           for name, entry in entries.items()):
        raise ValueError("the existing manifest uses a different configuration schema or unsupported variants; "
                         "use a new --out directory")
    full = entries.get("full")
    if cfg is not None and full is not None and _config_content(full["resolved_config"]) != _config_content(cfg):
        raise ValueError("the requested full configuration differs from the existing full configuration; "
                         "use a new --out directory")


def _config_diff(full: dict, variant: dict, prefix="") -> dict:
    differences = {}
    for key, value in full.items():
        if key == "_meta":
            continue
        dotted = prefix + key
        other = variant[key]
        if isinstance(value, dict):
            differences.update(_config_diff(value, other, dotted + "."))
        elif value != other:
            differences[dotted] = {"full": value, "variant": other}
    return differences


def build_manifest(args, previous: dict | None = None) -> dict:
    out = _path(args.out)
    names = _variants(args.variants)
    cfg = load_config(_path(args.config), args.override, dataset=args.dataset)
    _validate_manifest_compatibility(previous, cfg)
    manifest = copy.deepcopy(previous) if previous else {"schema_version": 1, "created_at": _now(), "variants": {}}
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported ablation manifest version")
    manifest.update(updated_at=_now(), status="pending", selected_variants=names,
                    config=str(_path(args.config)), dataset=args.dataset, common_overrides=args.override)
    for name in names:
        overrides = args.override + VARIANTS[name]
        resolved = load_config(_path(args.config), overrides, dataset=args.dataset)
        fallback = args.device or resolved["models"]["device"]
        if "," in fallback:
            raise ValueError("--device must name one device; use --devices for multi-device accuracy")
        if args.devices is not None and not args.devices.strip():
            raise ValueError("--devices must contain at least one device")
        fallback = device_slots(fallback, None, 1)[0]
        slots = device_slots(fallback, args.devices, args.workers_per_device)
        entry = {"config_hash": config_hash(resolved), "resolved_config": resolved,
                 "overrides": overrides, "config_diff": _config_diff(cfg, resolved)}
        prepared_split = str(Path(resolved["paths"]["prepared_root"]) / "split.txt")
        split = args.split or prepared_split
        scene_ids = _scenes(split, args.limit_scenes)
        output = out / name / "accuracy"
        existing = {path.parent.name for path in (output / "base" / "scenes").glob("*/semantic_predictions.npz")}
        extra = existing - set(scene_ids)
        if extra:
            raise ValueError(f"{output}: existing predictions include scenes outside this split "
                             f"({', '.join(sorted(extra))}); use a new --out directory")
        command = [sys.executable, "-m", "ov3d_refine.cli", "run",
                   "--config", str(_path(args.config)), "--out", str(output), "--split", split,
                   "--limit-scenes", str(args.limit_scenes), "--device", fallback,
                   "--threads-per-worker", str(args.threads_per_worker)]
        if args.dataset is not None:
            command.extend(["--dataset", args.dataset])
        for override in overrides:
            command.extend(["--override", override])
        command.extend(["--mode", "cached-replay", "--evaluate", "--fail-fast",
                        "--eval-workers", str(args.eval_workers),
                        "--workers-per-device", str(args.workers_per_device)])
        if args.devices is not None:
            command.extend(["--devices", args.devices])
        active_slots = slots[:len(scene_ids)]
        entry["accuracy"] = {"status": "pending", "command": command, "scenes": scene_ids,
                             "run_dir": str(output / "base"), "device": slots[0],
                             "threads_per_worker": args.threads_per_worker,
                             "devices": active_slots, "num_workers": len(active_slots),
                             "workers_per_device": args.workers_per_device}
        manifest["variants"][name] = entry
    return manifest


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_header(entry: dict, stage: dict) -> Path:
    cfg = entry["resolved_config"]
    _require(config_hash(cfg) == entry["config_hash"], "manifest configuration hash mismatch")
    run_dir = Path(stage["run_dir"])
    actual = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    _require(_config_content(actual) == _config_content(cfg), "resolved configuration differs from the manifest")
    _require(_read_json(run_dir / "run_meta.json")["config_hash"] == entry["config_hash"], "run configuration hash mismatch")
    with (run_dir / "split_manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    _require([row["scan_id"] for row in rows] == stage["scenes"], "run scene list differs from the manifest")
    return run_dir


def read_mask_summary(run_dir: Path, scenes: list[str], *, unrefined: bool = False) -> dict:
    """Summarize saved spatial regions from JSON without loading prediction masks."""
    _require(bool(scenes) and all(isinstance(scene, str) and scene for scene in scenes),
             "mask summary requires nonempty scene names")
    _require(len(scenes) == len(set(scenes)), "mask summary scene names must be distinct")
    total = top1_total = invalid_total = 0
    top1_complete = True
    source_fields = {"hierarchy_seed_count_total": "hierarchy_seeds",
                     "first_tier_proposal_count_total": "first_tier_proposals",
                     "lifted_proposal_count_total": "lifted_proposals"}
    source_totals = dict.fromkeys(source_fields, 0)
    max_count, max_dense = -1, -1.0
    max_count_scene = max_dense_scene = ""
    for scene in scenes:
        path = run_dir / "scenes" / scene / "scene_info.json"
        info = _read_json(path)
        _require(isinstance(info, dict), f"{path}: expected scene metadata")
        run, context = info.get("run"), info.get("context")
        _require(isinstance(run, dict) and isinstance(context, dict), f"{path}: missing run or context metadata")
        count, vertices = run.get("num_instances"), context.get("num_vertices")
        for key, value in (("run.num_instances", count), ("context.num_vertices", vertices)):
            _require(type(value) is int and value >= 0, f"{path}: {key} must be a nonnegative integer")
        semantics = run.get("semantics", {})
        _require(isinstance(semantics, dict), f"{path}: run.semantics must be a mapping")
        _require("valid_instances" in semantics, f"{path}: missing run.semantics.valid_instances")
        _require("invalid_instances" in run, f"{path}: missing run.invalid_instances")
        top1, invalid = semantics["valid_instances"], run["invalid_instances"]
        if top1 is None and invalid is None:
            top1_complete = False
        else:
            for key, value in (("run.semantics.valid_instances", top1), ("run.invalid_instances", invalid)):
                _require(type(value) is int and value >= 0, f"{path}: {key} must be a nonnegative integer")
            _require(top1 + invalid == count, f"{path}: valid and invalid mask counts do not sum to num_instances")
            top1_total += top1
            invalid_total += invalid
        consensus = run.get("consensus", {})
        _require(isinstance(consensus, dict), f"{path}: run.consensus must be a mapping")
        for field, key in source_fields.items():
            value = consensus.get(key)
            _require(type(value) is int and value >= 0,
                     f"{path}: run.consensus.{key} must be a nonnegative integer")
            source_totals[field] += value
        if unrefined:
            # Older builds inserted a second copy of the final segments into the first tier.
            final = run.get("final_instance_count")
            _require(type(final) is int and final >= 0 and
                     consensus["first_tier_proposals"] == consensus["hierarchy_seeds"] and
                     count == final + consensus["hierarchy_seeds"] + consensus["lifted_proposals"],
                     f"{path}: expected one block each of final segments, hierarchy and lifts; "
                     "rerun the refinement ablation with a fresh output directory")
        total += count
        dense = count * vertices / 2**30  # one byte per vertex/mask (bool or uint8), not packed storage
        _require(math.isfinite(dense), f"{path}: dense mask memory must be finite")
        if count > max_count:
            max_count, max_count_scene = count, scene
        if dense > max_dense:
            max_dense, max_dense_scene = dense, scene
    return {
        "mask_count_total": total,
        "mask_count_mean": total / len(scenes),
        "mask_count_max": max_count,
        "mask_count_max_scene": max_count_scene,
        "mask_top1_count_total": top1_total if top1_complete else None,
        "mask_invalid_count_total": invalid_total if top1_complete else None,
        "mask_dense_gib_max": max_dense,
        "mask_dense_gib_max_scene": max_dense_scene,
        **source_totals,
    }


def read_accuracy(entry: dict) -> dict:
    stage = entry.get("accuracy", {"status": "missing"})
    result = {"status": stage.get("status", "missing"), "valid": False}
    if result["status"] != "succeeded":
        result["error"] = stage.get("error", f"stage is {result['status']}")
        return result
    try:
        run_dir = _validate_header(entry, stage)
        status = _read_json(run_dir / "status.json")
        _require(not status.get("error") and not status["failed"] and not status["pending"], "accuracy run is incomplete or failed")
        _require(set(status["done"]) == set(stage["scenes"]) and len(status["done"]) == len(stage["scenes"]), "accuracy completed scenes differ")
        present = {p.parent.name for p in (run_dir / "scenes").glob("*/semantic_predictions.npz")}
        _require(present == set(stage["scenes"]), "accuracy predictions are incomplete or contain extra scenes")
        metrics = read_accuracy_summary(run_dir, entry["resolved_config"]["data"]["vocabulary"])
        reported_task = metrics.pop("inference_task", "all")
        _require(reported_task == entry["resolved_config"]["inference"]["task"], "accuracy output task differs")
        _require(metrics["num_scenes"] == len(stage["scenes"]), "accuracy metric scene count differs")
        _require(all(value is None or isinstance(value, (int, float)) and math.isfinite(value) for value in metrics.values()), "accuracy metrics must be finite numbers or null")
        result["metrics"] = metrics
        result["metadata"] = _read_json(run_dir / "run_meta.json")
        metadata = result["metadata"]
        _require(metadata["devices"] == stage["devices"] and
                 metadata["num_workers"] == stage["num_workers"] and
                 metadata["threads_per_worker"] == stage["threads_per_worker"],
                 "accuracy device slots, worker count, or threads differ from the manifest")
        result["valid"] = True
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as exc:
        result.update(status="invalid", error=str(exc))
    if result["valid"]:
        if entry["resolved_config"]["inference"]["task"] == "semantic":
            result["mask_summary_status"] = "not_applicable"
        else:
            consensus = entry["resolved_config"]["instances"]["consensus"]
            unrefined = consensus["enabled"] and not consensus["refine"]
            try:
                result["mask_summary"] = read_mask_summary(run_dir, stage["scenes"], unrefined=unrefined)
                result["mask_summary_status"] = "succeeded"
            except (OSError, ValueError, TypeError, OverflowError) as exc:
                # The unrefined control needs per-scene counts to verify its proposal pool.
                result.update(mask_summary_status="invalid", mask_summary_error=str(exc))
                if unrefined:
                    result.update(valid=False, status="invalid", error=str(exc))
    return result


def _run_provenance(metadata: dict) -> dict:
    sources = []
    if "yoloe_provenance" in metadata:
        sources.append(metadata)
    workers = metadata.get("workers", {})
    if not isinstance(workers, dict):
        raise ValueError("model provenance worker metadata is invalid")
    sources.extend(workers.values())
    if not sources:
        raise ValueError("model provenance is missing from this run or full")
    provenances = []
    for source in sources:
        provenance = source.get("yoloe_provenance") if isinstance(source, dict) else None
        if not isinstance(provenance, dict) or not provenance:
            raise ValueError("model provenance is missing from this run or a worker")
        provenances.append(provenance)
    if any(value != provenances[0] for value in provenances[1:]):
        raise ValueError("model provenance differs between workers in the same run")
    return provenances[0]


def _pair_provenance_error(reference_result: dict, variant_result: dict, ignored: set[str] | None = None,
                           reference_label: str = "reference") -> str | None:
    try:
        provenance = _run_provenance(variant_result.get("metadata", {}))
        reference_provenance = _run_provenance(reference_result.get("metadata", {}))
    except ValueError as exc:
        return str(exc)
    content = lambda values: {key: value for key, value in values.items() if key not in (ignored or ())}
    if content(provenance) != content(reference_provenance):
        return f"model provenance differs from {reference_label}"
    return None


def _provenance_error(name: str, result: dict, full_result: dict) -> str | None:
    # Allow only the provenance changes declared by each model ablation.
    ignored = {
        "names": {"prompts", "prompt_embeddings_sha256", "prompt_aggregation"},
        "one2one_posteriors": {"posterior_heads"},
    }.get(name, set())
    return _pair_provenance_error(full_result, result, ignored=ignored, reference_label="full")


def _comparison_error(name: str, entry: dict, full: dict | None, result: dict, full_result: dict) -> str | None:
    if not result["valid"]:
        return result.get("error", "invalid result")
    if not full_result.get("valid") or full is None:
        return "full result is missing or invalid"
    expected = apply_overrides(_config_content(full["resolved_config"]), VARIANTS[name])
    if _config_content(expected) != _config_content(entry["resolved_config"]):
        return "configuration differs beyond the declared ablation"
    if entry["accuracy"]["scenes"] != full["accuracy"]["scenes"]:
        return "scene lists differ from full"
    return _provenance_error(name, result, full_result)


def _refinement_comparison_error(reference: dict | None, variant: dict | None,
                                 reference_result: dict, variant_result: dict) -> str | None:
    if reference is None or not reference_result.get("valid"):
        return "reference result is missing or invalid"
    if variant is None or not variant_result.get("valid"):
        return "variant result is missing or invalid"
    reference_cfg = _config_content(reference["resolved_config"])
    consensus = reference_cfg["instances"]["consensus"]
    if not consensus["enabled"] or not consensus["refine"]:
        return "reference must enable consensus refinement"
    expected = apply_overrides(reference_cfg, ["instances.consensus.refine=false"])
    if _config_content(expected) != _config_content(variant["resolved_config"]):
        return "configuration differs beyond the refinement switch"
    if reference["accuracy"]["scenes"] != variant["accuracy"]["scenes"]:
        return "scene lists differ from reference"
    return _pair_provenance_error(reference_result, variant_result, reference_label="reference")


def _metric_deltas(metrics: dict, reference: dict) -> dict:
    return {"delta_" + key: value - reference[key] for key, value in metrics.items()
            if key != "num_scenes" and value is not None and reference.get(key) is not None}


def _comparison_metrics(result: dict) -> dict:
    return {**result.get("metrics", {}),
            **{key: value for key, value in result.get("mask_summary", {}).items()
               if value is None or type(value) in (int, float)}}


def _paired_comparison_row(reference_name: str, variant_name: str, entries: dict, results: dict,
                           error: str | None) -> dict:
    reference = entries.get(reference_name)
    reference_result, variant_result = results.get(reference_name, {}), results.get(variant_name, {})
    scenes = reference.get("accuracy", {}).get("scenes", []) if reference is not None else []
    row = {"reference": reference_name, "variant": variant_name,
           "accuracy_reference_status": reference_result.get("status", "missing"),
           "accuracy_variant_status": variant_result.get("status", "missing"),
           "accuracy_reference_error": reference_result.get("error", ""),
           "accuracy_variant_error": variant_result.get("error", ""),
           "accuracy_num_scenes": len(scenes), "accuracy_scenes": scenes,
           "accuracy_comparable": error is None, "accuracy_comparison_error": error or ""}
    if error is None:
        row.update(_metric_deltas(_comparison_metrics(variant_result), _comparison_metrics(reference_result)))
    return row


def _refinement_comparisons(entries: dict, results: dict) -> list[dict]:
    rows = []
    for reference_name, variant_name in REFINEMENT_PAIRS:
        reference, variant = entries.get(reference_name), entries.get(variant_name)
        reference_result, variant_result = results.get(reference_name, {}), results.get(variant_name, {})
        error = _refinement_comparison_error(reference, variant, reference_result, variant_result)
        rows.append(_paired_comparison_row(reference_name, variant_name, entries, results, error))
    return rows


def _proposal_source_comparison_error(reference: dict | None, variant: dict | None,
                                      reference_result: dict, variant_result: dict, source: str) -> str | None:
    if reference is None or not reference_result.get("valid"):
        return "reference result is missing or invalid"
    if variant is None or not variant_result.get("valid"):
        return "variant result is missing or invalid"
    reference_cfg = _config_content(reference["resolved_config"])
    consensus = reference_cfg["instances"]["consensus"]
    if not consensus["enabled"] or not consensus[source]:
        return f"reference must enable consensus and {source} proposals"
    expected = apply_overrides(reference_cfg, [f"instances.consensus.{source}=false"])
    if _config_content(expected) != _config_content(variant["resolved_config"]):
        return f"configuration differs beyond the {source} switch"
    if reference["accuracy"]["scenes"] != variant["accuracy"]["scenes"]:
        return "scene lists differ from reference"
    return _pair_provenance_error(reference_result, variant_result, reference_label="reference")


def _proposal_source_comparisons(entries: dict, results: dict) -> list[dict]:
    rows = []
    for reference_name, variant_name, source in PROPOSAL_SOURCE_PAIRS:
        error = _proposal_source_comparison_error(entries.get(reference_name), entries.get(variant_name),
                                                   results.get(reference_name, {}), results.get(variant_name, {}),
                                                   source)
        row = _paired_comparison_row(reference_name, variant_name, entries, results, error)
        row["proposal_source"] = source
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict], initial_fields: list[str]) -> None:
    fields = initial_fields + sorted({key for row in rows for key in row} - set(initial_fields))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in row.items()} for row in rows)


def collect_results(out: Path, manifest: dict) -> dict:
    entries = manifest["variants"]
    results = {name: read_accuracy(entry) for name, entry in entries.items()}
    full_result = results.get("full", {})
    rows = []
    for name, entry in entries.items():
        recorded = entry.get("accuracy", {})
        result = results[name]
        error = _comparison_error(name, entry, entries.get("full"), result, full_result)
        row = {"variant": name, "config_hash": entry["config_hash"],
               "accuracy_num_scenes": len(recorded.get("scenes", [])),
               "accuracy_scenes": recorded.get("scenes", []),
               "accuracy_devices": recorded.get("devices", []),
               "accuracy_num_workers": recorded.get("num_workers"),
               "accuracy_workers_per_device": recorded.get("workers_per_device"),
               "accuracy_status": result["status"], "accuracy_error": result.get("error", ""),
               "accuracy_comparable": error is None, "accuracy_comparison_error": error or "",
               "mask_summary_status": result.get("mask_summary_status", "unavailable"),
               "mask_summary_error": result.get("mask_summary_error", "")}
        if result["valid"]:
            metrics = result["metrics"]
            row.update(metrics)
            row.update(result.get("mask_summary", {}))
            if error is None:
                row.update(_metric_deltas(_comparison_metrics(result), _comparison_metrics(full_result)))
        rows.append(row)
    pairs = _refinement_comparisons(entries, results) + _proposal_source_comparisons(entries, results)
    report = {"variants": rows, "paired_comparisons": pairs}
    _write_json(out / "ablation_summary.json", report)
    _write_csv(out / "ablation_summary.csv", rows, ["variant", "accuracy_status"])
    _write_csv(out / "ablation_paired_comparisons.csv", pairs, ["reference", "variant", "accuracy_comparable"])
    return report


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    out = _path(args.out)
    try:
        if args.collect_only:
            manifest = _read_json(out / MANIFEST)
            _validate_manifest_compatibility(manifest)
            report = collect_results(out, manifest)
            count = sum(row["mask_summary_status"] == "succeeded" for row in report["variants"])
            print(f"Collected {len(report['variants'])} variants ({count} mask summaries) to {out}")
            return 0
        previous = _read_json(out / MANIFEST) if (out / MANIFEST).exists() else None
        manifest = build_manifest(args, previous)
        for name in manifest["selected_variants"]:
            entry = manifest["variants"][name]
            details = {"config_hash": entry["config_hash"], "config_diff": entry["config_diff"],
                       "accuracy_num_scenes": len(entry["accuracy"]["scenes"]),
                       "accuracy_devices": entry["accuracy"]["devices"],
                       "accuracy_num_workers": entry["accuracy"]["num_workers"]}
            print(f"[{name}] {json.dumps(details, ensure_ascii=False)}", flush=True)
            print(f"[{name}/accuracy] {shlex.join(entry['accuracy']['command'])}", flush=True)
        if args.dry_run:
            return 0
        out.mkdir(parents=True, exist_ok=True)
        manifest["status"] = "running"
        _write_json(out / MANIFEST, manifest)
        for name in manifest["selected_variants"]:
            entry = manifest["variants"][name]
            stage = entry["accuracy"]
            stage.update(status="running", started_at=_now())
            _write_json(out / MANIFEST, manifest)
            try:
                subprocess.run(stage["command"], cwd=REPO_ROOT, check=True)
                stage["status"] = "succeeded"
                validation = read_accuracy(entry)
                if not validation["valid"]:
                    raise ValueError(validation["error"])
            except (subprocess.CalledProcessError, OSError, ValueError, KeyboardInterrupt) as exc:
                stage.update(status="failed", error=str(exc) or type(exc).__name__,
                             returncode=getattr(exc, "returncode", 130 if isinstance(exc, KeyboardInterrupt) else 1))
                manifest.update(status="failed", updated_at=_now())
                _write_json(out / MANIFEST, manifest)
                collect_results(out, manifest)
                print(f"{name}/accuracy failed: {stage['error']}", file=sys.stderr)
                return stage["returncode"] or 1
            finally:
                stage["finished_at"] = _now()
                manifest["updated_at"] = _now()
                _write_json(out / MANIFEST, manifest)
        manifest.update(status="succeeded", updated_at=_now())
        _write_json(out / MANIFEST, manifest)
        collect_results(out, manifest)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"ablation error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
