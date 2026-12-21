from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..config import DATASETS, FRAME_BUDGET, REPO_ROOT, load_config, validate_frame_selection
from .prepared import link_scene_assets
from .scannet import FRAME_IDS_FILE, META_FILE, POSES_FILE, color_relpath, depth_relpath, scene_dir
from .sens import COLOR_COMPRESSION_JPEG, index_sens, read_color_bytes, read_depth

FORMAT_VERSION = 1
PNG_COMPRESSION = 3


def sampling_metadata(max_candidate_frames: int | None, frame_stride: int | None) -> dict:
    validate_frame_selection(max_candidate_frames, frame_stride)
    rule = (f"valid_ids[::{frame_stride}]" if frame_stride is not None else
            f"valid_ids[unique(rint(linspace(0, n_valid - 1, {max_candidate_frames})))]")
    return {"max_candidate_frames": max_candidate_frames, "frame_stride": frame_stride, "candidate_rule": rule}


def uniform_candidates(valid_ids: np.ndarray, max_candidate_frames: int = FRAME_BUDGET) -> np.ndarray:
    return select_candidates(valid_ids, max_candidate_frames, None)


def select_candidates(valid_ids: np.ndarray, max_candidate_frames: int | None, frame_stride: int | None) -> np.ndarray:
    validate_frame_selection(max_candidate_frames, frame_stride)
    ids = np.unique(np.asarray(valid_ids, dtype=np.int64))
    if frame_stride is not None:
        return ids[::frame_stride]
    if ids.size <= max_candidate_frames:
        return ids
    pick = np.unique(np.rint(np.linspace(0, ids.size - 1, max_candidate_frames)).astype(np.int64))
    return ids[pick]


def _intrinsics_json(m4: np.ndarray, width: int, height: int) -> dict:
    return {"K": m4[:3, :3].tolist(), "width": int(width), "height": int(height)}


def is_prepared(out_dir: Path) -> bool:
    meta_path = out_dir / META_FILE
    if not meta_path.is_file():
        return False
    meta = json.loads(meta_path.read_text())
    files = [POSES_FILE, FRAME_IDS_FILE]
    files += [p for f in meta["frame_ids"] for p in (color_relpath(f), depth_relpath(f))]
    return all((out_dir / p).is_file() for p in files)


def prepare_scene(scene_id: str, raw_root: str | Path, out_root: str | Path,
                  overwrite: bool = False, *, label_tsv: str | Path | None = None,
                  mesh_suffix: str = "_vh_clean_2.ply", max_candidate_frames: int | None = FRAME_BUDGET,
                  frame_stride: int | None = None) -> dict:
    out_root = Path(out_root)
    final = out_root / scene_id
    source_scene = scene_dir(raw_root, scene_id).resolve()
    if final.resolve() == source_scene or source_scene in final.resolve().parents:
        raise ValueError(f"{final}: prepared output must be outside the source scene directory")
    sampling = sampling_metadata(max_candidate_frames, frame_stride)
    if not overwrite and is_prepared(final):
        meta = json.loads((final / META_FILE).read_text())
        if any(meta.get(key) != value for key, value in sampling.items()):
            raise ValueError(f"{final}: frame selection differs; use a different prepared root or --overwrite")
        meta.update(link_scene_assets(scene_id, raw_root, final, label_tsv=label_tsv, mesh_suffix=mesh_suffix))
        (final / META_FILE).write_text(json.dumps(meta, indent=1))
        return {"status": "skipped", **meta}

    t0 = time.perf_counter()
    sens_path = scene_dir(raw_root, scene_id) / f"{scene_id}.sens"
    index = index_sens(sens_path)
    index_time = time.perf_counter() - t0
    if index.color_compression != COLOR_COMPRESSION_JPEG:
        raise ValueError(f"{sens_path}: colour compression {index.color_compression}; D1 copies JPEG bytes")

    valid = np.flatnonzero(index.pose_valid)
    cand = select_candidates(valid, max_candidate_frames, frame_stride)

    tmp = out_root / f".{scene_id}.tmp-{os.getpid()}"
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        (tmp / "color").mkdir(parents=True)
        (tmp / "depth").mkdir()
        assets = link_scene_assets(scene_id, raw_root, tmp, label_tsv=label_tsv, mesh_suffix=mesh_suffix)
        bytes_written = 0
        empty_depth = 0
        for fid in cand:
            jpeg = read_color_bytes(index, fid)
            size = Image.open(io.BytesIO(jpeg)).size
            if size != (index.color_width, index.color_height):
                raise ValueError(f"{scene_id} frame {fid}: JPEG is {size}, header says "
                                 f"{(index.color_width, index.color_height)}")
            (tmp / color_relpath(fid)).write_bytes(jpeg)
            depth = read_depth(index, fid)
            empty_depth += int(not depth.any())
            ok, png = cv2.imencode(".png", depth, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
            if not ok:
                raise OSError(f"{scene_id} frame {fid}: PNG encoding failed")
            (tmp / depth_relpath(fid)).write_bytes(png.tobytes())
            bytes_written += len(jpeg) + png.nbytes
        np.save(tmp / POSES_FILE, index.poses[cand])
        np.save(tmp / FRAME_IDS_FILE, cand.astype(np.int64))
        bytes_written += (tmp / POSES_FILE).stat().st_size + (tmp / FRAME_IDS_FILE).stat().st_size

        meta = {
            **assets,
            "format_version": FORMAT_VERSION,
            "scene_id": scene_id,
            "sens_path": str(sens_path),
            "sens_file_size": index.file_size,
            "sens_header_sha256": index.header_sha256,
            "sensor_name": index.sensor_name,
            "color_intrinsics": _intrinsics_json(index.color_intrinsic, index.color_width, index.color_height),
            "depth_intrinsics": _intrinsics_json(index.depth_intrinsic, index.depth_width, index.depth_height),
            "color_extrinsic": index.color_extrinsic.tolist(),
            "depth_extrinsic": index.depth_extrinsic.tolist(),
            "depth_shift": index.depth_shift,
            "num_frames_total": index.num_frames,
            "num_frames_valid_pose": int(valid.size),
            **sampling,
            "num_candidates": int(cand.size),
            "num_candidates_empty_depth": empty_depth,
            "frame_ids": cand.tolist(),
            "bytes_written": int(bytes_written),
            "index_time_s": index_time,
            "prep_wall_time_s": time.perf_counter() - t0,
        }
        (tmp / META_FILE).write_text(json.dumps(meta, indent=1))
        if final.exists():
            shutil.rmtree(final)
        os.rename(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"status": "prepared", **meta}


REPORT_KEYS = ("num_frames_total", "num_frames_valid_pose", "num_candidates", "num_candidates_empty_depth",
               "prep_wall_time_s", "index_time_s", "bytes_written")


def _resolve(path: str) -> Path:
    p = Path(path)
    return (p if p.is_absolute() or p.exists() else REPO_ROOT / p).resolve()


def _read_split(path: Path) -> list[str]:
    lines = (l.split("#")[0].strip() for l in path.read_text().splitlines())
    return [l for l in lines if l]


def _worker(scene_id: str, raw_root: str, out_root: str, overwrite: bool,
            vocabulary: str = "scannet200", label_tsv: str | None = None,
            mesh_suffix: str = "_vh_clean_2.ply", max_candidate_frames: int | None = FRAME_BUDGET,
            frame_stride: int | None = None) -> dict:
    cv2.setNumThreads(1)
    try:
        prepare = prepare_scene
        if vocabulary == "replica51":
            from .replica import prepare_scene as prepare
        elif vocabulary == "scannetpp100":
            from .scannetpp import prepare_scene as prepare
        kwargs = {} if vocabulary in ("replica51", "scannetpp100") else {
            "label_tsv": label_tsv, "mesh_suffix": mesh_suffix}
        meta = prepare(scene_id, raw_root, out_root, overwrite=overwrite, max_candidate_frames=max_candidate_frames,
                       frame_stride=frame_stride, **kwargs)
        return {"scene_id": scene_id, "status": meta["status"], **{k: meta[k] for k in REPORT_KEYS},
                "linked_files": meta["linked_files"], "missing_evaluation_files": meta["missing_evaluation_files"]}
    except Exception as exc:
        return {"scene_id": scene_id, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare ScanNet, ScanNet++ or Replica frames and link mesh/GT files")
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--override", action="append", default=[])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--config", default="configs/base.yaml", help="source of paths")
    ap.add_argument("--dataset", choices=DATASETS, help="default: dataset selected in the configuration")
    ap.add_argument("--raw-root", help="default: paths.raw_root")
    ap.add_argument("--out-root", help="default: paths.prepared_root")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--report", default="manifests/prepare_report.json")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override, dataset=args.dataset)
    raw_root = os.path.abspath(args.raw_root or cfg["paths"]["raw_root"])
    out_root = os.path.abspath(args.out_root or cfg["paths"]["prepared_root"])
    split_file = _resolve(args.split_file)

    scenes = list(dict.fromkeys(_read_split(split_file)))
    Path(out_root).mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    rows: dict[str, dict] = {}

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(_worker, s, str(raw_root), str(out_root), args.overwrite,
                               cfg["data"]["vocabulary"], cfg["paths"]["label_tsv"], cfg["data"]["mesh_suffix"],
                               cfg["views"]["max_candidate_frames"], cfg["views"]["frame_stride"])
                   for s in scenes]
        for fut in as_completed(futures):
            row = fut.result()
            rows[row["scene_id"]] = row
            detail = row.get("error") or (f"{row['num_candidates']} cand / {row['num_frames_valid_pose']} valid / "
                                          f"{row['num_frames_total']} frames, {row['prep_wall_time_s']:.1f}s")
            print(f"[{len(rows)}/{len(scenes)}] {row['scene_id']} {row['status']}: {detail}", flush=True)

    ordered = [rows[s] for s in scenes]
    ok = [r for r in ordered if r["status"] != "failed"]
    if len(ok) == len(scenes):
        temporary_split = Path(out_root) / f".split.txt.tmp-{os.getpid()}"
        temporary_split.write_text("".join(f"{scene}\n" for scene in scenes))
        temporary_split.replace(Path(out_root) / "split.txt")
    report = {
        "split_file": str(split_file),
        "raw_root": str(raw_root),
        "out_root": str(out_root),
        **sampling_metadata(cfg["views"]["max_candidate_frames"], cfg["views"]["frame_stride"]),
        "workers": args.workers,
        "run_wall_time_s": time.perf_counter() - t0,
        "num_scenes": len(scenes),
        "num_failed": len(scenes) - len(ok),
        "totals": {k: sum(r[k] for r in ok) for k in REPORT_KEYS},
        "scenes": ordered,
    }
    report_path = Path(args.report) if Path(args.report).is_absolute() else REPO_ROOT / args.report
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1))
    print(f"report: {report_path}")
    return 0 if len(ok) == len(scenes) else 1


if __name__ == "__main__":
    sys.exit(main())
