"""Measure uncached YOLOE from decoded BGR frames to host-resident masks and scores."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import deque
from pathlib import Path

import cv2
import torch

from ov3d_refine.cli import _positive_int, _prepared_split, _read_split
from ov3d_refine.config import DATASETS, load_config
from ov3d_refine.data.scannet import load_frameset
from ov3d_refine.pipeline import _decode, io_pool, load_models, set_cpu_threads
from ov3d_refine.runtime.workers import configure_worker, inference_threads


def read_bgr(path):
    return _decode(Path(path).read_bytes(), path)


def measure_scene(scene, cfg, detector, pool):
    frames = load_frameset(scene, cfg["paths"]["prepared_root"])
    ids = frames.frame_ids.tolist()
    views = cfg["views"]
    budget, stride = views["max_candidate_frames"], views["frame_stride"]
    if (frames.max_candidate_frames, frames.frame_stride) != (budget, stride):
        raise ValueError(f"{scene}: prepared frame selection differs from config")
    valid = frames.num_frames_valid_pose
    expected = (valid + stride - 1) // stride if stride is not None else min(budget, valid)
    if not ids or len(ids) != expected:
        raise ValueError(f"{scene}: expected {expected} prepared frames, found {len(ids)}")
    images = list(pool.map(read_bgr, frames.color_paths))
    sizes = [image.shape[:2] for image in images]
    batch = detector.batch
    window = max(2 * batch, 8)
    device = detector.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()

    # Match the scene pipeline's bounded letterbox window and the batches it keeps in flight (YoloE.in_flight: one, or
    # more with CPU inference streams).
    stop = min(window, len(ids))
    ready = deque(pool.submit(detector.letterbox, image) for image in images[:stop])
    in_flight, results = deque(), []
    for i in range(0, len(ids), batch):
        end = min(i + batch, len(ids))
        tensors = [ready.popleft().result() for _ in range(i, end)]
        next_stop = min(end + window, len(ids))
        ready.extend(pool.submit(detector.letterbox, image) for image in images[stop:next_stop])
        stop = next_stop
        pending = detector.submit(sizes[i:end], tensors, ids[i:end])
        while len(in_flight) >= detector.in_flight:
            results.extend(detector.collect(in_flight.popleft()))
        in_flight.append(pending)
    while in_flight:
        results.extend(detector.collect(in_flight.popleft()))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if [p.frame_id for p in results] != ids:
        raise RuntimeError(f"{scene}: detector outputs do not match prepared frames")
    return {"scene": scene, "frames": len(ids), "detections": sum(len(p.scores) for p in results),
            "seconds": elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--device", help="Default: models.device from the config")
    parser.add_argument("--threads-per-worker", type=_positive_int)
    parser.add_argument("--torch-threads", type=_positive_int)
    parser.add_argument("--opencv-threads", type=_positive_int)
    parser.add_argument("--repeats", type=_positive_int, default=3)
    parser.add_argument("--split", help="Default: the selected prepared split")
    parser.add_argument("--limit-scenes", type=_positive_int)
    parser.add_argument("--out", required=True, type=Path, help="Output JSON file")
    args = parser.parse_args()
    cfg = load_config(args.config, args.set, dataset=args.dataset)
    split = args.split or _prepared_split(cfg)
    scenes = _read_split(split)[:args.limit_scenes]
    if not scenes or len(scenes) != len(set(scenes)):
        raise ValueError("split must contain distinct scenes")
    device = args.device or cfg["models"]["device"]
    threads, = inference_threads(args.threads_per_worker or 0, [device])
    set_cpu_threads(threads.cpp)
    torch_threads = args.torch_threads or threads.torch
    opencv_threads = args.opencv_threads or threads.opencv
    configure_worker(opencv_threads, torch_threads=torch_threads, streams=() if args.torch_threads else threads.streams)
    models = load_models(cfg, device)
    configure_worker(opencv_threads, torch_threads=torch_threads)
    pool = io_pool()
    measure_scene(scenes[0], cfg, models.yoloe, pool)
    records = []
    for repeat in range(args.repeats):
        for scene in scenes:
            record = measure_scene(scene, cfg, models.yoloe, pool)
            records.append({"repeat": repeat + 1, **record})
        print(f"{args.dataset} pass {repeat + 1}/{args.repeats} finished", flush=True)
    mean_s = statistics.mean(r["seconds"] for r in records)
    report = {
        "dataset": args.dataset, "split": split, "num_scenes": len(scenes), "repeats": args.repeats,
        "warmup_scene": scenes[0], "warmup_runs": 1,
        "scope": "decoded BGR to host-resident packed masks, detection scores and raw class posteriors",
        "device": str(models.device), "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(models.device) if models.device.type == "cuda" else None,
        "threads": {"cpp": threads.cpp, "torch": torch.get_num_threads(), "opencv": cv2.getNumThreads(),
                    "letterbox_workers": max(2, min(16, threads.cpp))},
        "yoloe": models.yoloe.provenance, "mean_s_per_scene": mean_s, "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(records)} timed scenes, mean {mean_s:.6f} s/scene", flush=True)


if __name__ == "__main__":
    main()
