from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

from .config import DATASETS, INFERENCE_TASKS, REPO_ROOT, expected_prediction_file, load_config


def _read_split(path: str) -> list[str]:
    scenes = []
    for item in path.split(","):
        split = Path(item)
        split = split if split.is_absolute() else REPO_ROOT / split
        scenes.extend(line.partition("#")[0].strip() for line in split.read_text().splitlines()
                      if line.partition("#")[0].strip())
    return scenes


def _prepared_split(cfg: dict) -> str:
    split = Path(cfg["paths"]["prepared_root"]) / "split.txt"
    if not split.is_absolute():
        split = REPO_ROOT / split
    if not split.is_file():
        raise FileNotFoundError(f"{split}: prepared scene list missing; rerun prepare for this configuration")
    return str(split)


def _single_config(raw: str) -> str:
    if not raw.strip() or "," in raw:
        raise argparse.ArgumentTypeError("exactly one configuration file is required")
    return raw


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return value


def _nonnegative_int(raw: str) -> int:
    value = int(raw)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def _tasks(raw: str) -> list[str]:
    tasks = [item.strip() for item in raw.split(",")]
    if not tasks or any(task not in INFERENCE_TASKS for task in tasks) or len(set(tasks)) != len(tasks):
        raise argparse.ArgumentTypeError(f"expected distinct comma-separated tasks from {INFERENCE_TASKS}")
    return tasks


def _task_config(cfg: dict, task: str) -> dict:
    selected = copy.deepcopy(cfg)
    selected["inference"]["task"] = task
    return selected


def _load_task_config(args) -> dict:
    overrides = list(args.override)
    classes = getattr(args, "classes", None)
    if getattr(args, "classes_file", None) is not None:
        path = Path(args.classes_file)
        classes = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    if classes is not None:
        overrides.append("data.custom_classes=" + json.dumps(classes, ensure_ascii=False))
    if getattr(args, "scannetpp_instance_classes", None) is not None:
        overrides.append(f"data.scannetpp_instance_classes={args.scannetpp_instance_classes}")
    if args.task is not None:
        overrides.append(f"inference.task={args.task}")
    if getattr(args, "extent_validation", False):
        overrides.append("inference.extent_validation=true")
    return load_config(args.config, overrides, dataset=args.dataset)


def cmd_run(args) -> None:
    from .runtime.batch import device_slots, run_batch

    cfg = _load_task_config(args)
    if cfg["data"]["custom_classes"] is not None and args.evaluate:
        raise ValueError("--evaluate is unavailable for custom classes: their local IDs do not match benchmark GT")
    scenes = _read_split(args.split or _prepared_split(cfg))
    if args.limit_scenes:
        scenes = scenes[:args.limit_scenes]
    out_root = Path(args.out)
    out_root = out_root if out_root.is_absolute() else REPO_ROOT / out_root
    slots = device_slots(args.device or cfg["models"]["device"], args.devices, args.workers_per_device)
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else None
    if artifacts_dir is not None and not artifacts_dir.is_absolute():
        artifacts_dir = REPO_ROOT / artifacts_dir
    run_batch(cfg, scenes, out_root, args.mode, slots,
              threads=args.threads_per_worker, fail_fast=args.fail_fast, artifacts_dir=artifacts_dir)
    if args.evaluate:
        cmd_evaluate(argparse.Namespace(run_dir=str(out_root / "base"), allow_partial=False,
                                        workers=args.eval_workers, threads_per_worker=args.threads_per_worker))
        if cfg["inference"]["extent_validation"]:
            cmd_evaluate_extents(argparse.Namespace(run_dir=str(out_root / "base"), workers=args.eval_workers))


def cmd_export_artifacts(args) -> None:
    from .predictions import require_final_top1_scores
    from .runtime.artifacts import export_saved_scene

    run_dir, out_root = Path(args.run_dir), Path(args.out)
    run_dir = run_dir if run_dir.is_absolute() else REPO_ROOT / run_dir
    require_final_top1_scores(run_dir)
    out_root = out_root if out_root.is_absolute() else REPO_ROOT / out_root
    cfg = load_config(run_dir / "resolved_config.yaml", args.override)
    if cfg["inference"]["task"] not in ("all", "instance-top1"):
        raise ValueError("export-artifacts requires inference.task=all or instance-top1")
    scenes = (_read_split(args.split) if args.split else
              (run_dir / "split_manifest.csv").read_text().split()[1:])
    if args.limit_scenes:
        scenes = scenes[:args.limit_scenes]
    if not scenes or len(set(scenes)) != len(scenes):
        raise ValueError("export requires a nonempty scene list without duplicates")
    for i, scene in enumerate(scenes, 1):
        output = export_saved_scene(run_dir / "scenes" / scene, cfg, out_root)
        print(f"[{i}/{len(scenes)}] {scene} artifacts: {output}", flush=True)


def cmd_evaluate_extents(args) -> None:
    from .evaluate.extent_run import evaluate_extents

    run_dir = REPO_ROOT / args.run_dir
    result = evaluate_extents(run_dir, workers=args.workers)
    print(json.dumps(result["top1_ap_points"], indent=2))
    print(run_dir / "aggregate" / "extent_validation.json")


def cmd_evaluate_nms_budgets(args) -> None:
    from .evaluate.budget_run import evaluate_nms_budgets

    report = evaluate_nms_budgets(args.joint_run, args.fixed_run, args.out, budgets=args.budgets,
                                  independent_run=args.independent_run,
                                  workers=args.workers, prepared_root=args.prepared_root,
                                  one_per_geometry_cluster=args.one_per_geometry_cluster,
                                  class_agnostic_nms_iou=args.class_agnostic_nms_iou,
                                  compare_top1_calibration=args.compare_top1_calibration,
                                  include_complete=args.include_complete)
    print(json.dumps(report["budgets"], indent=2))
    print(args.out)


def cmd_evaluate(args) -> None:
    from .evaluate.run_eval import evaluate_run, headline

    run_dir = Path(args.run_dir)
    run_dir = run_dir if run_dir.is_absolute() else REPO_ROOT / run_dir
    cfg = load_config(run_dir / "resolved_config.yaml")
    if cfg["data"]["custom_classes"] is not None:
        raise ValueError("custom-class runs cannot be evaluated against benchmark GT IDs")
    expected = set((run_dir / "split_manifest.csv").read_text().split()[1:])
    prediction_file = expected_prediction_file(cfg)
    present = {path.relative_to(run_dir / "scenes").parts[0]
               for path in (run_dir / "scenes").glob(f"*/{prediction_file}")}
    if present - expected:
        raise SystemExit(f"{run_dir}: predictions contain scenes outside the selected split: "
                         f"{', '.join(sorted(present - expected))}; use a clean run directory")
    if present != expected and not args.allow_partial:
        raise SystemExit(f"{run_dir}: {len(present)}/{len(expected)} scenes have predictions (run incomplete or "
                         "failed); refusing to evaluate a partial run (use --allow-partial to override)")
    threads = args.threads_per_worker
    if threads == 0:
        from .runtime.workers import cpu_workers
        threads = max(1, cpu_workers() // args.workers)
    result = evaluate_run(run_dir, cfg["paths"]["prepared_root"],
                          cfg["data"]["vocabulary"], workers=args.workers,
                          threads_per_worker=threads,
                          scannetpp_submission_dir=getattr(args, "scannetpp_submission_dir", None))
    metrics = headline(result)
    print(run_dir.name, json.dumps({key: round(value, 4) if isinstance(value, float) else value
                                     for key, value in metrics.items()}), flush=True)


def cmd_benchmark(args) -> None:
    import time

    import cv2
    import torch

    from .models.calibration import provenance as calibration_provenance
    from .pipeline import configuration_header, ledger_dict, load_models, run_scene, run_scene_uncached, \
        set_cpu_threads
    from .runtime.benchmark import STAGE_PARENTS, compare_task_records, \
        gpu_peak_memory, summarize_records, summarize_total, task_order
    from .runtime.timing import cuda_sync
    from .runtime.workers import configure_worker, inference_threads
    from .top1_calibration import provenance as top1_calibration_provenance, transductive
    from .types import RunLedger

    cfg = _load_task_config(args)
    tasks = args.tasks or [cfg["inference"]["task"]]
    if len(tasks) == 1:
        cfg = _task_config(cfg, tasks[0])
    task_configs = {task: _task_config(cfg, task) for task in tasks}
    # The benchmark discards predictions and measures only the per-scene inference phase of a run.
    deferred_tasks = [task for task, task_cfg in task_configs.items() if transductive(task_cfg)]
    total = args.timing == "total"
    if total and len(tasks) > 1:
        raise ValueError("--timing total measures a single task")
    scenes = _read_split(args.split or _prepared_split(cfg))[:args.limit_scenes or None]
    if not scenes:
        raise ValueError("split contains no scenes")
    if len(scenes) != len(set(scenes)):
        raise ValueError("split contains duplicate scene ids")
    device = args.device or cfg["models"]["device"]
    selected = torch.device(device)
    if args.gpu_memory and selected.type != "cuda":
        raise ValueError("--gpu-memory requires a CUDA device")
    if selected.type == "cuda":
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        device = f"cuda:{index}"
    threads, = inference_threads(args.threads_per_worker, [device])
    cpu_threads = set_cpu_threads(threads.cpp)
    configure_worker(threads.opencv, torch_threads=threads.torch, streams=threads.streams)
    out_dir = Path(args.out)
    out_dir = out_dir if out_dir.is_absolute() else REPO_ROOT / out_dir
    metadata = {"mode": "uncached", "status": "running", "configs_in_run": ["base"],
                "threads_per_worker": args.threads_per_worker, "cpu_threads": cpu_threads,
                "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads(),
                "os_cache_controlled": False, "exclusive_gpu": device, "repeats": args.repeats,
                "num_scenes": len(scenes), "warmup_runs": len(tasks), "warmup_tasks": tasks, "warmup_scene": scenes[0],
                "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
                "timing": args.timing, "stage_timing": not total,
                "gpu_memory": args.gpu_memory,
                **({} if total else {"stage_parents": STAGE_PARENTS}),
                "scene_timing_excludes": ["model_loading", "warmup", "prediction_export", "evaluation"],
                "image_prediction_cache": False,
                "tasks": tasks, "task_order": "rotate_per_scene_repeat", "task_benchmark_version": 2,
                "input_verification": False,
                "output_verification": {"enabled": False, "reference_task": "all", "comparisons": 0,
                                        "status": "disabled"}}
    configuration_header(out_dir, cfg, scenes, metadata)
    if len(tasks) > 1:
        for task, task_cfg in task_configs.items():
            configuration_header(out_dir / "tasks" / task, task_cfg, scenes, {"task": task})
    if deferred_tasks:
        metadata["scene_timing_excludes"].append("transductive_top1_calibration")
        for task in deferred_tasks:
            task_configs[task]["semantics"]["top1_calibration_table"] = None
    summary_path = out_dir / "latency_summary.json"
    summary_path.unlink(missing_ok=True)
    (out_dir / "output_verification.json").unlink(missing_ok=True)
    records_path = out_dir / "benchmark_records.json"
    if total:  # no per-scene records: do not leave a previous run's next to this summary
        records_path.unlink(missing_ok=True)
    records = []
    try:
        models = load_models(cfg, device, verify_inputs=False)
        configure_worker(threads.opencv, torch_threads=threads.torch)
        metadata.update(model_load_time_s=models.load_time_s, text_feature_times=models.text_times,
                        yoloe_provenance=models.yoloe.provenance,
                        class_calibration=calibration_provenance(cfg),
                        top1_calibration=top1_calibration_provenance(cfg))
        for task in tasks:
            run_scene_uncached(scenes[0], task_configs[task], models, stage_timing=not total)
        # Ultralytics can change PyTorch's intra-op thread count on the I/O thread that initializes the predictor.
        # After warm-up, read the count on this thread, which runs the timed forward passes.
        metadata.update(torch_threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads())
        if total:
            # One timer around all scene runs back to back: no per-scene or stage timers, outputs discarded.
            task, runs = tasks[0], 0
            cuda_sync()
            if args.gpu_memory:
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            for repeat in range(args.repeats):
                for scene in scenes:
                    run_scene(scene, task_configs[task], models, ledger=RunLedger(stage_timing=False))
                    runs += 1
                    print(f"rep{repeat} {scene} {task} {time.perf_counter() - started:.3f}s elapsed", flush=True)
            cuda_sync()
            summary, comparison = {"base": summarize_total(time.perf_counter() - started, runs)}, {}
            if args.gpu_memory:
                summary["base"]["gpu_memory"] = gpu_peak_memory(device)
        else:
            for repeat in range(args.repeats):
                for scene_index, scene in enumerate(scenes):
                    for task in task_order(tasks, repeat * len(scenes) + scene_index):
                        if args.gpu_memory:
                            torch.cuda.reset_peak_memory_stats(device)
                        run, ledger = run_scene_uncached(scene, task_configs[task], models)
                        record = {"repeat": repeat, "scene": scene, "config": "base", "task": task,
                                  **ledger_dict(ledger), "num_leaves": run.num_leaves}
                        if args.gpu_memory:
                            record["gpu_memory"] = gpu_peak_memory(device)
                        records.append(record)
                        print(f"rep{repeat} {scene} {task} {ledger.wall_time:.3f}s", flush=True)
                        del run
            summary = ({"base": summarize_records(records)} if len(tasks) == 1 else
                       {task: summarize_records([record for record in records if record["task"] == task])
                        for task in tasks})
            comparison = compare_task_records(records, tasks)
        metadata["status"] = "complete"
        summary_path.write_text(json.dumps({"summary": summary, "comparison": comparison, "meta": metadata},
                                           indent=1))
    except BaseException as exc:
        metadata.update(status="failed", error=repr(exc))
        raise
    finally:
        if not total:
            records_path.write_text(json.dumps(records, indent=1))
        configuration_header(out_dir, cfg, scenes, metadata)
    print(json.dumps(summary, indent=1))


def cmd_prepare(args) -> None:
    from .data.prepare import main

    cfg = load_config(args.config, args.override, dataset=args.dataset)
    argv = ["--config", args.config, "--split-file", args.split_file or cfg["data"]["split_file"],
            "--workers", str(args.workers)]
    if args.dataset is not None:
        argv.extend(["--dataset", args.dataset])
    for override in args.override:
        argv.extend(["--override", override])
    for option in ("raw_root", "out_root", "report"):
        value = getattr(args, option)
        if value is not None:
            argv.extend(["--" + option.replace("_", "-"), str(value)])
    if args.overwrite:
        argv.append("--overwrite")
    sys.exit(main(argv))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ov3d_refine")
    commands = parser.add_subparsers(dest="cmd", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", type=_single_config, default="configs/base.yaml")
    prepare.add_argument("--dataset", choices=DATASETS, help="default: dataset selected in the configuration")
    prepare.add_argument("--split-file")
    prepare.add_argument("--override", action="append", default=[])
    prepare.add_argument("--workers", type=_positive_int, default=8)
    prepare.add_argument("--raw-root")
    prepare.add_argument("--out-root")
    prepare.add_argument("--overwrite", action="store_true")
    prepare.add_argument("--report")
    prepare.set_defaults(fn=cmd_prepare)
    for name, function in (("run", cmd_run), ("benchmark", cmd_benchmark)):
        command = commands.add_parser(name)
        command.add_argument("--config", type=_single_config,
                             default="configs/base.yaml")
        command.add_argument("--dataset", choices=DATASETS, help="default: dataset selected in the configuration")
        command.add_argument("--override", action="append", default=[])
        vocabulary_options = command.add_mutually_exclusive_group()
        vocabulary_options.add_argument("--scannetpp-instance-classes", type=int, choices=(84, 100),
                                        help="ScanNet++ v2 instance classes (default: 84 official, 100: all)")
        vocabulary_options.add_argument("--classes", nargs="+", metavar="TEXT",
                                        help="custom class names (quote each phrase); disables calibration and priors")
        vocabulary_options.add_argument("--classes-file", metavar="PATH",
                                        help="UTF-8 custom vocabulary, one class per line; blank/# lines ignored")
        command.add_argument("--split", help="override scene list; default: paths.prepared_root/split.txt")
        command.add_argument("--limit-scenes", type=_nonnegative_int, default=0)
        command.add_argument("--out", required=True)
        command.add_argument("--device", help="default: models.device from the configuration")
        task_options = command.add_mutually_exclusive_group()
        task_options.add_argument("--task", choices=INFERENCE_TASKS, help="default: inference.task (all)")
        command.add_argument("--threads-per-worker", type=_nonnegative_int, default=0,
                             help="CPU threads per inference process (0 = size thread pools automatically "
                                  "for the selected devices and active processes)")
        if name == "run":
            command.add_argument("--extent-validation", action="store_true",
                                 help="save per-class scores and rerank exact cross-tier duplicates for "
                                      "evaluate-extents (all or instance-top1)")
            command.add_argument("--mode", choices=["uncached", "cached-replay"], default="cached-replay")
            command.add_argument("--fail-fast", action="store_true")
            command.add_argument("--devices", help="comma-separated visible CUDA devices, e.g. 0,1")
            command.add_argument("--workers-per-device", type=_positive_int, default=1,
                                 help="resident inference processes per device")
            command.add_argument("--evaluate", action="store_true", help="evaluate after successful inference")
            command.add_argument("--eval-workers", type=_positive_int, default=1)
            command.add_argument("--artifacts-dir", help="also export artifacts to "
                                 "<dir>/<dataset>/<scene> (dense masks, PLY, PNG and summary)")
        else:
            command.add_argument("--repeats", type=_positive_int, default=3)
            task_options.add_argument("--tasks", type=_tasks,
                                      help="compare comma-separated tasks with interleaved scene runs")
            command.add_argument("--timing", choices=["stages", "total"], default="stages",
                                 help="stages: per-scene latency and pipeline stage times; total: only the "
                                      "total elapsed time and mean time per scene, with stage timing disabled "
                                      "in the pipeline (one task)")
            command.add_argument("--gpu-memory", action="store_true",
                                 help="record peak PyTorch allocated and reserved GPU memory in bytes "
                                      "(CUDA only; disabled by default)")
            # Older timing scripts explicitly opted out of output verification.
            command.add_argument("--no-verify-outputs", action="store_true", help=argparse.SUPPRESS)
        command.set_defaults(fn=function)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--run-dir", required=True)
    evaluate.add_argument("--scannetpp-submission-dir", type=Path, metavar="DIR",
                          help="also export dense ScanNet++ Top-1 labels as <scene>.txt for the official evaluator")
    evaluate.add_argument("--allow-partial", action="store_true")
    evaluate.add_argument("--workers", type=_positive_int, default=1)
    evaluate.add_argument("--threads-per-worker", type=_nonnegative_int, default=0,
                          help="threads per evaluation worker (0 = available physical cores divided among the "
                               "workers)")
    evaluate.set_defaults(fn=cmd_evaluate)
    extents = commands.add_parser("evaluate-extents", help="compare extent selection and deduplicated Top-1 AP")
    extents.add_argument("--run-dir", required=True, help="base directory of a run with --extent-validation")
    extents.add_argument("--workers", type=_positive_int, default=1, help="concurrent evaluation processes")
    extents.set_defaults(fn=cmd_evaluate_extents)
    budget = commands.add_parser("evaluate-nms-budgets", help="evaluate ranked Top-1 masks from one or more runs",
                                 description="Supply at least one Top-1 run. Multiple runs are compared at equal budgets.")
    budget.add_argument("--joint-run", help="base directory of the joint Top-1 run")
    budget.add_argument("--fixed-run", help="base directory of the fixed-label Top-1 run")
    budget.add_argument("--independent-run", help="base directory of the independent class-wise soft-NMS Top-1 run")
    budget.add_argument("--compare-top1-calibration", metavar="TABLE",
                        help="compare a raw --joint-run with the same masks scored using builtin or a JSON table")
    budget.add_argument("--out", required=True, help="output JSON report")
    budget.add_argument("--budgets", type=_positive_int, nargs="+", default=[50, 100, 300])
    budget.add_argument("--workers", type=_positive_int, default=1)
    budget.add_argument("--prepared-root", help="location of the prepared evaluation data if moved")
    dedup_group = budget.add_mutually_exclusive_group()
    dedup_group.add_argument("--one-per-geometry-cluster", action="store_true",
                             help="keep one ranked prediction per all-tier IoU >= 0.95 component")
    dedup_group.add_argument("--class-agnostic-nms-iou", type=float, metavar="TH",
                             help="apply greedy class-agnostic hard NMS at vertex IoU >= TH (in (0, 1])")
    budget.add_argument("--include-complete", action="store_true",
                        help="also evaluate complete (untruncated) filtered lists alongside equal budgets")
    budget.set_defaults(fn=cmd_evaluate_nms_budgets)
    artifacts = commands.add_parser("export-artifacts", help="export artifacts from saved run predictions")
    artifacts.add_argument("--run-dir", required=True, help="run directory containing resolved_config.yaml")
    artifacts.add_argument("--out", required=True, help="export to <out>/<dataset>/<scene>")
    artifacts.add_argument("--override", action="append", default=[], help="e.g. paths.prepared_root=/data/prepared")
    artifacts.add_argument("--split", help="scene list to export; default: the run's split_manifest.csv")
    artifacts.add_argument("--limit-scenes", type=_nonnegative_int, default=0)
    artifacts.set_defaults(fn=cmd_export_artifacts)
    args = parser.parse_args(argv)
    if args.cmd == "evaluate-nms-budgets" and not any((args.joint_run, args.fixed_run, args.independent_run)):
        budget.error("supply at least one of --joint-run, --fixed-run or --independent-run")
    args.fn(args)


if __name__ == "__main__":
    main()
