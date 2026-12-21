#!/usr/bin/env python3
"""Download and verify the ScanNet++ v2 validation RGB-D assets (50 scenes)."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import stat
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path, PurePosixPath

ENDPOINT = "https://scannetpp.mlsg.cit.tum.de/scannetpp/download/v2"
DEFAULT_TOKEN = Path("/home/ooo/data_download/.token")
METADATA = (
    "splits/nvs_sem_val.txt", "metadata/scene_types.json",
    "metadata/semantic_classes.txt", "metadata/instance_classes.txt",
    "metadata/semantic_benchmark/top100.txt",
    "metadata/semantic_benchmark/top100_instance.txt",
    "metadata/semantic_benchmark/map_benchmark.csv",
)
# Remote name, extracted local name. None denotes a non-archive asset.
ASSETS = (
    ("scans/mesh_aligned_0.05.zip", "scans/mesh_aligned_0.05.ply"),
    ("scans/mesh_aligned_0.05_mask.txt", None),
    ("scans/segments.zip", "scans/segments.json"),
    ("scans/segments_anno.zip", "scans/segments_anno.json"),
    ("iphone/colmap.zip", "iphone/colmap"),
    ("iphone/pose_intrinsic_imu.zip", "iphone/pose_intrinsic_imu.json"),
    ("iphone/depth.zip", "iphone/depth.bin"),
    ("iphone/rgb_mask.zip", "iphone/rgb_mask.mkv"),
    ("iphone/rgb.mkv", None),
)
MANIFEST = "download_manifest.json"


class DownloadError(RuntimeError):
    """A public, credential-free download error."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def fingerprint(path: Path, root: Path) -> list[dict]:
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    if not files or any(p.is_symlink() or not p.is_file()
                        or (p.stat().st_size == 0 and not p.name.endswith("_mask.txt")) for p in files):
        raise DownloadError(f"missing or empty asset: {path.relative_to(root)}")
    return [{"path": str(p.relative_to(root)), "bytes": p.stat().st_size,
             "sha256": sha256_file(p)} for p in files]


def verified(record: dict | None, root: Path, *, full_hash: bool = False) -> bool:
    if not record or not record.get("files"):
        return False
    for item in record["files"]:
        relative = PurePosixPath(item["path"])
        if relative.is_absolute() or ".." in relative.parts:
            return False
        path = root.joinpath(*relative.parts)
        if path.is_symlink() or not path.is_file() or path.stat().st_size != item["bytes"]:
            return False
        if full_hash and sha256_file(path) != item["sha256"]:
            return False
    return True


def download(remote: str, target: Path, token: str, *, attempts: int = 8) -> dict:
    """Resume a temporary file if the server honors Range; never log its URL."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    url = ENDPOINT + "?" + urllib.parse.urlencode({"version": "v1", "token": token, "file": remote})
    for attempt in range(attempts):
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                status = response.status
                content_length = response.headers.get("Content-Length")
                total = None
                if status == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if not match or int(match[1]) != offset:
                        raise DownloadError(f"invalid byte range for {remote}")
                    total = int(match[3])
                    mode = "ab"
                elif status == 200:
                    # Some endpoints ignore Range. Safely restart rather than append.
                    offset = 0
                    mode = "wb"
                    if content_length is not None:
                        total = int(content_length)
                else:
                    raise DownloadError(f"unexpected HTTP {status} for {remote}")
                written = offset
                last_report = written
                with part.open(mode) as output:
                    while data := response.read(4 << 20):
                        output.write(data)
                        written += len(data)
                        if written - last_report >= 256 << 20:
                            print(f"  {remote}: {written:,}" + (f"/{total:,}" if total else "") + " bytes", flush=True)
                            last_report = written
                if ((written == 0 and not remote.endswith("_mask.txt"))
                        or (total is not None and written != total)):
                    raise OSError("incomplete response")
            digest = sha256_file(part)
            os.replace(part, target)
            time.sleep(0.25)
            return {"source_bytes": written, "source_sha256": digest}
        except urllib.error.HTTPError as exc:
            code = exc.code
            if code == 416 and offset:
                # Do not guess that a partial file is complete without a size check.
                part.unlink(missing_ok=True)
            elif code in (401, 403):
                raise DownloadError(f"HTTP {code}: ScanNet++ token is invalid, expired, or lacks access") from None
            elif code == 404:
                raise DownloadError(f"HTTP 404: asset not found: {remote}") from None
            elif code == 406:
                raise DownloadError("HTTP 406: the ScanNet++ download protocol needs updating") from None
            elif code != 429 and code < 500:
                raise DownloadError(f"HTTP {code} while downloading {remote}") from None
            problem = f"HTTP {code}"
        except DownloadError:
            raise
        except (OSError, urllib.error.URLError, TimeoutError, ValueError, http.client.HTTPException):
            problem = "network transfer interrupted"
        if attempt + 1 == attempts:
            raise DownloadError(f"{remote}: {problem}; rerun to resume the temporary download") from None
        print(f"  {remote}: {problem}; retry {attempt + 1}/{attempts - 1}", flush=True)
        time.sleep(min(2 ** attempt, 30))
    raise AssertionError("unreachable")


def extract_archive(archive: Path, target: Path) -> None:
    """CRC-check during extraction, reject unsafe members, publish atomically."""
    tmp = target.parent / f".extract-{target.name}-{uuid.uuid4().hex}"
    tmp.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                name = PurePosixPath(member.filename)
                if (name.is_absolute() or ".." in name.parts or "\\" in member.filename
                        or stat.S_ISLNK(member.external_attr >> 16)):
                    raise DownloadError(f"unsafe archive entry in {archive.name}")
                output = tmp.joinpath(*name.parts)
                if member.is_dir():
                    output.mkdir(parents=True, exist_ok=True)
                else:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as source, output.open("xb") as destination:
                        shutil.copyfileobj(source, destination, length=4 << 20)
        extracted = tmp / target.name
        if not extracted.exists():
            raise DownloadError(f"{archive.name}: expected extracted asset {target.name}")
        if target.exists() and target.is_dir():
            # This occurs only for an incomplete/unverified prior extraction.
            previous = target.with_name(f".old-{target.name}-{uuid.uuid4().hex}")
            os.replace(target, previous)
            try:
                os.replace(extracted, target)
            except BaseException:
                os.replace(previous, target)
                raise
            shutil.rmtree(previous)
        else:
            os.replace(extracted, target)
    except (zipfile.BadZipFile, EOFError, RuntimeError) as exc:
        if isinstance(exc, DownloadError):
            raise
        archive.unlink(missing_ok=True)
        raise DownloadError(f"invalid or corrupt ZIP archive: {archive.name}; rerun to download again") from None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def scene_list(root: Path) -> list[str]:
    scenes = [s.strip() for s in (root / METADATA[0]).read_text().splitlines() if s.strip()]
    if len(scenes) != 50 or len(set(scenes)) != 50 or any(not re.fullmatch(r"[a-zA-Z0-9_-]+", s) for s in scenes):
        raise DownloadError("expected the 50 distinct official nvs_sem_val scene IDs")
    return scenes


def check_classes(root: Path) -> None:
    semantic = (root / "metadata/semantic_benchmark/top100.txt").read_text().splitlines()
    instance = (root / "metadata/semantic_benchmark/top100_instance.txt").read_text().splitlines()
    if (len(semantic) != 100 or len(instance) != 84 or len(set(semantic)) != 100
            or len(set(instance)) != 84 or not set(instance).issubset(semantic)):
        raise DownloadError("benchmark vocabulary must contain 100 semantic and 84 instance classes")


def run(args: argparse.Namespace) -> None:
    root = args.out_root.resolve()
    manifest_path = root / MANIFEST
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "dataset": "scannetpp", "version": "v2", "split": "nvs_sem_val",
        "source_endpoint": ENDPOINT, "assets": {}}
    if (manifest.get("dataset"), manifest.get("version"), manifest.get("split")) != (
            "scannetpp", "v2", "nvs_sem_val"):
        raise DownloadError("existing manifest does not describe ScanNet++ v2 nvs_sem_val")
    records = manifest["assets"]
    manifest_lock = threading.Lock()
    token = "" if args.verify else args.token_file.read_text().strip()
    if not args.verify and not token:
        raise DownloadError("empty token file")
    if not args.verify:
        root.mkdir(parents=True, exist_ok=True)

    def ensure(remote: str, local: str | None = None) -> None:
        with manifest_lock:
            record = records.get(remote)
        if verified(record, root, full_hash=True):
            print(f"verified {local or remote}", flush=True)
            return
        if args.verify:
            raise DownloadError(f"missing or mismatched asset: {local or remote}")
        target = root / (local or remote)
        downloaded = root / remote
        print(f"downloading {remote}", flush=True)
        # Completed archives surviving a crash are CRC-checked by extraction.
        if local and downloaded.is_file():
            source = {"source_bytes": downloaded.stat().st_size, "source_sha256": sha256_file(downloaded)}
        else:
            source = download(remote, downloaded, token)
        if local:
            extract_archive(downloaded, target)
        record = {**source, "files": fingerprint(target, root)}
        with manifest_lock:
            records[remote] = record
            atomic_json(manifest_path, manifest)
        if local:
            downloaded.unlink(missing_ok=True)

    for remote in METADATA:
        ensure(remote)
    check_classes(root)
    scenes = scene_list(root)
    manifest["scene_ids"] = scenes
    if args.limit_scenes:
        scenes = scenes[:args.limit_scenes]
    if args.metadata_only:
        print("ScanNet++ v2 metadata ready: 50 scenes, 100 semantic / 84 instance classes", flush=True)
        return
    def process_scene(i: int, scene: str) -> None:
        print(f"scene {i}/{len(scenes)}: {scene}", flush=True)
        for remote, local in ASSETS:
            ensure(f"data/{scene}/{remote}", f"data/{scene}/{local}" if local else None)
        print(f"scene ready: {scene}", flush=True)

    # Keep only a bounded number of in-flight scenes and preserve submission
    # order, so the first two official scenes are always prioritized.
    workers = 1 if args.verify else args.workers
    print(f"processing {len(scenes)} scenes with {workers} download worker(s)", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        remaining = iter(enumerate(scenes, 1))
        pending = {pool.submit(process_scene, i, scene)
                   for i, scene in [next(remaining) for _ in range(min(workers, len(scenes))) ]}
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
                for _ in done:
                    item = next(remaining, None)
                    if item is not None:
                        pending.add(pool.submit(process_scene, *item))
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    if not args.verify:
        manifest["complete"] = len(scenes) == 50
        atomic_json(manifest_path, manifest)
    print(f"ScanNet++ v2 validation assets ready: {len(scenes)} scenes at {root}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-file", type=Path, default=DEFAULT_TOKEN)
    parser.add_argument("--out-root", type=Path, default=Path(__file__).resolve().parents[2] / "data_scannetpp_v2")
    parser.add_argument("--verify", action="store_true", help="verify all asset checksums without network or token")
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--limit-scenes", type=int, default=0, help="download/verify the first N official scenes; 0 means all 50")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2,
                        help="parallel scene downloads, capped at two to respect the source server (default: 2)")
    args = parser.parse_args()
    if args.limit_scenes < 0 or args.limit_scenes > 50:
        parser.error("--limit-scenes must be between 0 and 50")
    try:
        run(args)
    except (DownloadError, OSError, ValueError, KeyError) as exc:
        # Never print arbitrary urllib exceptions, request objects, or token values.
        message = str(exc) if isinstance(exc, DownloadError) else f"{type(exc).__name__}: local data/configuration failure"
        print(f"error: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
