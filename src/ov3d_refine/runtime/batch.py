from __future__ import annotations

import json
import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from ..config import cpu_yoloe_params, device_cache_root
from .workers import bounded_results, configure_worker, inference_threads, worker_environment

_STATE = None


def device_slots(device: str, devices: str | None, workers_per_device: int) -> list[str]:
    if workers_per_device < 1:
        raise ValueError("--workers-per-device must be >= 1")
    selected = [item.strip() for item in (devices or device).split(",")]
    selected = [f"cuda:{item}" if item.isdecimal() else "cuda:0" if item == "cuda" else item for item in selected]
    if any(not item or (item != "cpu" and not (item.startswith("cuda:") and item[5:].isdecimal()))
           for item in selected):
        raise ValueError("--devices expects comma-separated CUDA devices (cuda:0,cuda:1 or 0,1), or cpu")
    selected = [f"cuda:{int(item[5:])}" if item.startswith("cuda:") else item for item in selected]
    if len(set(selected)) != len(selected):
        raise ValueError("duplicate devices; use --workers-per-device for multiple workers on one device")
    return selected * workers_per_device


def _initialize(cfg, mode: str, slot, out_root: Path, artifacts_dir: Path | None = None):
    global _STATE
    import cv2
    import torch
    from ..models.calibration import check as check_calibration, provenance as calibration_provenance
    from ..pipeline import load_models, set_cpu_threads, top1_class_factors
    from ..top1_calibration import provenance as top1_calibration_provenance
    from .cache import ArtifactCache

    worker_id, device, threads = slot
    cpu_threads = set_cpu_threads(threads.cpp)
    configure_worker(threads.opencv, torch_threads=threads.torch, streams=threads.streams)
    if device.startswith("cuda:"):
        torch.cuda.set_device(device)
    check_calibration(cfg)  # the calibration table must exist and match before any inference
    top1_class_factors(cfg)  # Check a fixed Top-1 table only when explicitly enabled.
    # Cached replay loads the YOLOE model at the first cache miss only.
    models = load_models(cfg, device, lazy=mode != "uncached")
    # Importing Ultralytics (in load_models) calls cv2.setNumThreads(0): configure the frameworks again,
    # as cmd_benchmark does, so that runs use the OpenCV threads that benchmarks measure.
    configure_worker(threads.opencv, torch_threads=threads.torch)
    cache = None if mode == "uncached" else ArtifactCache(device_cache_root(cfg, device))
    meta = {"worker_id": worker_id, "device": device, "model_load_time_s": models.load_time_s,
            "yoloe_provenance": models.yoloe.provenance,
            "class_calibration": calibration_provenance(cfg),
            "top1_calibration": top1_calibration_provenance(cfg),
            "text_feature_times": models.text_times, "cpu_threads": cpu_threads,
            "torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads()}
    if artifacts_dir is not None:
        meta["artifacts_dir"] = str(artifacts_dir)
    _STATE = (cfg, models, cache, out_root, meta)


def _initialize_from_queue(cfg, mode, slots, out_root, artifacts_dir):
    _initialize(cfg, mode, slots.get(), out_root, artifacts_dir)


def _start(scene: str):
    """GPU phase of one scene: stream every frame's prediction into the C++ scene."""
    import torch

    from ..pipeline import start_scene
    from ..types import RunLedger
    from .timing import cuda_sync

    cfg, models, cache, out_root, meta = _STATE
    t_scene = time.perf_counter()
    ledger = RunLedger()
    cuda_sync()
    try:
        pending = start_scene(scene, cfg, models, cache=cache, ledger=ledger)
    finally:
        # Read PyTorch's intra-op thread count on the thread that runs YOLOE batches.
        # The I/O thread that initializes the predictor can have a different count.
        meta["torch_threads"] = torch.get_num_threads()
    return pending, t_scene


def _failure(exc: BaseException) -> dict:
    """Result fields of a failed scene, formatted where the exception is caught.

    Passing the exception itself on (and re-raising it on the helper thread) would keep the failed scene
    alive in a reference cycle through its traceback's frames until the garbage collector runs.
    """
    return {"ok": False, "error": repr(exc), "traceback": "".join(traceback.format_exception(exc))}


def _complete(scene: str, started, failure: dict | None = None) -> dict:
    """CPU phase: finish the C++ scene and write its predictions (safe on a helper thread)."""
    from ..pipeline import write_scene_outputs

    cfg, models, cache, out_root, meta = _STATE
    result = {"scene": scene, "worker": meta, **(failure or {})}
    t_scene = time.perf_counter()
    if failure is None:
        try:
            pending, t_scene = started
            run = pending.finish()
            run.ledger.wall_time = time.perf_counter() - t_scene
            write_scene_outputs(out_root / "base" / "scenes" / scene, run)
            if "artifacts_dir" in meta:
                from .artifacts import export_saved_scene
                export_saved_scene(out_root / "base" / "scenes" / scene, cfg, meta["artifacts_dir"])
            result["ok"] = True
        except Exception as exc:
            result.update(_failure(exc))
    result["wall_time_s"] = time.perf_counter() - t_scene
    result["cache_stats"] = dict(cache.stats) if cache is not None else None
    return result


def _infer_scene(scene: str) -> dict:
    try:
        started = _start(scene)
    except Exception as exc:
        return _complete(scene, None, _failure(exc))
    return _complete(scene, started)


def _infer_pipelined(scenes: list[str]):
    """Yield scene results; scene k's C++ tail and output writing overlap scene k+1's GPU phase."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ov3d-finish") as finisher:
        pending = None
        try:
            for scene in scenes:
                try:
                    started, failure = _start(scene), None
                except Exception as exc:
                    started, failure = None, _failure(exc)
                if pending is not None:
                    result, pending = pending.result(), None
                    yield result
                pending = finisher.submit(_complete, scene, started, failure)
            if pending is not None:
                result, pending = pending.result(), None
                yield result
        except BaseException:
            # Interrupted (e.g. Ctrl-C) while the helper thread completed the previous scene: report it
            # before stopping. ``pending`` is None at every yield, so GeneratorExit never reports here.
            if pending is not None:
                yield pending.result()
            raise


def _calibrate_batch(cfg: dict, run_dir: Path, scenes: list[str], artifacts_dir: Path | None) -> dict:
    """Fit one table to this split's raw outputs and publish the calibrated Top-1 scores."""
    import numpy as np

    from ..pipeline import top1_class_factors
    from ..top1_calibration import build_run_table, calibrate_outputs, provenance
    from .cache import atomic_write
    from .npz import savez_compressed

    table = build_run_table(cfg, run_dir, scenes)
    path = run_dir / "top1_calibration.json"
    atomic_write(path, lambda f: f.write((json.dumps(table, indent=1) + "\n").encode()))
    table_cfg = {**cfg, "semantics": {**cfg["semantics"], "top1_calibration_table": str(path.resolve())}}
    class_ids, factors = top1_class_factors(table_cfg)
    for scene in scenes:
        scene_dir = run_dir / "scenes" / scene
        predictions = scene_dir / "instance_predictions" / "instances.npz"
        with np.load(predictions, allow_pickle=False) as archive:
            arrays = dict(archive)
        calibrate_outputs(arrays, class_ids, factors)
        atomic_write(predictions, lambda f: savez_compressed(f, arrays))
        if artifacts_dir is not None:
            from .artifacts import export_saved_scene
            export_saved_scene(scene_dir, cfg, artifacts_dir)
    return {**provenance(table_cfg), "mode": "transductive"}


def run_batch(cfg: dict, scenes: list[str], out_root: Path, mode: str, slots: list[str],
              *, threads: int = 0, fail_fast: bool = False, artifacts_dir: Path | None = None) -> None:
    from ..config import load_config
    from ..pipeline import configuration_header
    from ..top1_calibration import transductive
    from .cache import atomic_write

    if not scenes:
        raise ValueError("split contains no scenes")
    if len(scenes) != len(set(scenes)):
        raise ValueError("split contains duplicate scene ids (workers must own distinct scenes)")
    if threads < 0:
        raise ValueError("--threads-per-worker must be >= 0 (0 = automatic)")
    if not slots:
        raise ValueError("at least one device slot is required")
    out_root = Path(out_root)
    run_dir = out_root / "base"
    task = cfg["inference"]["task"]
    if artifacts_dir is not None and task not in ("all", "instance-top1"):
        raise ValueError("artifact export requires inference.task=all or instance-top1")
    resolved = run_dir / "resolved_config.yaml"
    if resolved.is_file():
        previous = load_config(resolved)
        previous_task = previous["inference"]["task"]
        if previous_task != task:
            raise ValueError(f"{run_dir}: existing run uses inference.task={previous_task}; "
                             f"use a new --out for inference.task={task}")
        if previous["data"]["scannetpp_instance_classes"] != cfg["data"]["scannetpp_instance_classes"]:
            raise ValueError(f"{run_dir}: existing run uses different ScanNet++ instance classes; use a new --out")
        if (previous["data"]["custom_classes"] is not None or cfg["data"]["custom_classes"] is not None):
            if (previous["data"]["vocabulary"], previous["data"]["custom_classes"]) != \
                    (cfg["data"]["vocabulary"], cfg["data"]["custom_classes"]):
                raise ValueError(f"{run_dir}: existing run uses a different vocabulary; use a new --out")
    slots = slots[:len(scenes)]
    thread_mode = mode
    if mode == "cached-replay" and threads == 0 and "cpu" in slots:
        from .. import _core
        from .cache import ArtifactCache

        # Entries of another precision or other kernels (or of versions before them) are not replayed.
        precision = cfg["models"]["cpu_precision"]
        native = cfg["models"]["cpu_kernels"] == "native" and _core.cpu_kernels_available()
        if not ArtifactCache(device_cache_root(cfg, "cpu")).has_yoloe_entries(
                scenes, {"precision": precision, **cpu_yoloe_params(native, precision)}):
            thread_mode = "uncached"
    counts = inference_threads(threads, slots, mode=thread_mode)
    cpu_threads = counts[0].cpp
    status = {"done": [], "failed": [], "pending": list(scenes)}
    workers = {}
    meta = {"mode": mode, "inference_task": task, "configs_in_run": ["base"], "devices": slots,
            "num_workers": len(slots), "threads_per_worker": threads, "cpu_threads": cpu_threads,
            "workers": workers}
    if artifacts_dir is not None:
        meta["artifacts_dir"] = str(artifacts_dir)
    auto_calibration = transductive(cfg)
    worker_cfg, worker_artifacts = cfg, artifacts_dir
    inferred_scenes = status["done"]
    if auto_calibration:
        # Every worker emits raw scores. The class factors depend on all scenes, across workers.
        worker_cfg = {**cfg, "semantics": {**cfg["semantics"], "top1_calibration_table": None}}
        worker_artifacts = None
        status["top1_calibration"] = "pending"
        inferred_scenes = status["awaiting_calibration"] = []

    def save_status():
        atomic_write(run_dir / "status.json", lambda f: f.write(json.dumps(status, indent=1).encode()))

    def collect(result):
        scene = result["scene"]
        status["pending"].remove(scene)
        if result["ok"]:
            inferred_scenes.append(scene)
        else:
            status["failed"].append({key: result[key] for key in ("scene", "error", "traceback")})
        worker = result["worker"]
        workers[str(worker["worker_id"])] = {**worker, "cache_stats": result["cache_stats"]}
        count = len(scenes) - len(status["pending"])
        outcome = "ok" if result["ok"] else f"FAILED: {result['error']}"
        print(f"[{count}/{len(scenes)}] {scene} {outcome} ({result['wall_time_s']:.1f}s; "
              f"worker {worker['worker_id']} {worker['device']})", flush=True)
        save_status()
        if not result["ok"] and fail_fast:
            raise RuntimeError(f"{scene}: {result['error']}")

    save_status()
    configuration_header(run_dir, cfg, scenes, meta)
    try:
        if len(slots) == 1:
            _initialize(worker_cfg, mode, (0, slots[0], counts[0]), out_root, worker_artifacts)
            results = _infer_pipelined(scenes)
            try:
                for result in results:
                    collect(result)
            finally:
                results.close()
        else:
            context = mp.get_context("spawn")
            queue = context.Queue()
            for i, device in enumerate(slots):
                queue.put((i, device, counts[i]))
            try:
                with worker_environment(cpu_threads), ProcessPoolExecutor(
                        max_workers=len(slots), mp_context=context, initializer=_initialize_from_queue,
                        initargs=(worker_cfg, mode, queue, out_root, worker_artifacts)) as pool:
                    results = bounded_results(pool, _infer_scene, scenes, len(slots))
                    try:
                        for result in results:
                            collect(result)
                    finally:
                        results.close()
            finally:
                queue.close()
                queue.join_thread()
        if auto_calibration and not status["failed"]:
            meta["top1_calibration"] = _calibrate_batch(cfg, run_dir, scenes, artifacts_dir)
            status.update(top1_calibration="complete", done=status.pop("awaiting_calibration"))
    except BaseException as exc:
        status["error"] = {"error": repr(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        global _STATE
        _STATE = None
        for key in ("done", "pending"):
            selected = set(status[key])
            status[key] = [scene for scene in scenes if scene in selected]
        if workers and not auto_calibration:
            meta["top1_calibration"] = next(iter(workers.values()))["top1_calibration"]
        if len(workers) == 1:
            worker = next(iter(workers.values()))
            for key in ("model_load_time_s", "yoloe_provenance"):
                if key in worker:
                    meta[key] = worker[key]
        configuration_header(run_dir, cfg, scenes, meta)
        text_times = {key: worker["text_feature_times"] for key, worker in workers.items()}
        if len(slots) == 1 and text_times:
            text_times = next(iter(text_times.values()))
        (out_root / "text_feature_times.json").write_text(json.dumps(text_times, indent=1))
        if mode != "uncached":
            totals = {key: sum(worker["cache_stats"][key] for worker in workers.values())
                      for key in ("hits", "misses", "writes")}
            (out_root / "cache_stats.json").write_text(json.dumps(totals, indent=1))
        save_status()
    if status["failed"]:
        raise RuntimeError(f"{len(status['failed'])} scene(s) failed; see status.json")
