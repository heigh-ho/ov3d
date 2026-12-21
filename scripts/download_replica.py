#!/usr/bin/env python3
"""Download the published OpenYOLO3D Replica bundle without changing vertex order."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

URL = ("https://drive.usercontent.google.com/download?"
       "id=1FneLaYaClWDO51L9lIvlTQbheh5SfOFD&export=download&confirm=t")
ARCHIVE_BYTES = 1_850_040_608
ARCHIVE_SHA256 = "8c129b4d94f36ef5a256594d0cf4135c263adec83f07db3b6fb3cc5c55c1036a"
SOURCE_SCRIPT = "https://github.com/aminebdj/OpenYOLO3D/blob/main/scripts/get_replica_dataset.sh"
SCENES = tuple(f"office{i}" for i in range(5)) + tuple(f"room{i}" for i in range(3))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(4 << 20), b""):
            digest.update(data)
    return digest.hexdigest()


def download_archive(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    offset = path.stat().st_size if path.exists() else 0
    if offset > ARCHIVE_BYTES:
        raise ValueError(f"{path}: exceeds published archive size; use a new archive path")
    failures = 0
    last_report = offset
    while offset < ARCHIVE_BYTES:
        request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-{ARCHIVE_BYTES - 1}"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                expected = f"bytes {offset}-{ARCHIVE_BYTES - 1}/{ARCHIVE_BYTES}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError("download server did not honor the requested archive byte range")
                with path.open("ab") as stream:
                    while data := response.read(4 << 20):
                        stream.write(data)
                        offset += len(data)
                        if offset - last_report >= 64 << 20:
                            print(f"downloaded {offset:,}/{ARCHIVE_BYTES:,} bytes", flush=True)
                            last_report = offset
            if offset < ARCHIVE_BYTES:
                raise OSError("archive connection ended early")
        except (OSError, urllib.error.URLError) as exc:
            offset = path.stat().st_size if path.exists() else 0
            failures += 1
            if failures >= 6:
                raise RuntimeError(f"download interrupted at {offset:,} bytes; rerun to resume") from exc
            print(f"retrying from {offset:,} bytes: {exc}", flush=True)
            time.sleep(min(failures * 2, 10))
    print(f"archive complete: {path}", flush=True)


def extract_replica(archive: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; use --verify to check it or choose another --out-root")
    tmp = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
    if tmp.exists():
        raise FileExistsError(tmp)
    archive_sha = sha256_file(archive)
    if archive_sha != ARCHIVE_SHA256:
        raise ValueError(f"{archive}: SHA256 differs from the published bundle; download a fresh archive")
    prefix = "OpenYOLO3D/replica/"
    try:
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(archive) as bundle:
            members = [m for m in bundle.infolist() if m.filename.startswith(prefix)]
            if not members:
                raise ValueError("archive has no OpenYOLO3D/replica subtree")
            for member in members:
                relative = PurePosixPath(member.filename[len(prefix):])
                if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
                    raise ValueError(f"unsafe archive entry: {member.filename}")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f"archive symlink is not permitted: {member.filename}")
                target = tmp.joinpath(*relative.parts)
                if member.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.open(member) as source, target.open("xb") as output:
                        shutil.copyfileobj(source, output)
        verify_bundle(tmp)
        provenance = {"source_script": SOURCE_SCRIPT, "download_url": URL,
                      "archive": str(archive.resolve()), "archive_bytes": archive.stat().st_size,
                      "archive_sha256": archive_sha, "scene_ids": list(SCENES),
                      "mesh_sha256": {s: sha256_file(tmp / s / f"{s}_mesh.ply") for s in SCENES}}
        (tmp / "bundle_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
        tmp.rename(destination)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def verify_bundle(root: Path) -> None:
    """Check published scene/frame coverage and point-order GT lengths."""
    from ov3d_refine.data.replica import index_scene

    for scene in SCENES:
        index = index_scene(scene, root)
        if index.frame_ids.tolist() != list(range(200)):
            raise ValueError(f"{scene}: expected the published 200 RGB-D frames")
        vertices = faces = 0
        with index.mesh_path.open("rb") as stream:
            for _ in range(100):
                line = stream.readline().decode("ascii").strip()
                if line.startswith("element vertex "):
                    vertices = int(line.split()[-1])
                elif line.startswith("element face "):
                    faces = int(line.split()[-1])
                if line == "end_header":
                    break
        if vertices <= 0 or faces <= 0:
            raise ValueError(f"{scene}: expected a mesh with vertices and faces")
        with (root / "ground_truth" / f"{scene}.txt").open() as stream:
            gt_rows = sum(bool(line.strip()) for line in stream)
        if gt_rows != vertices:
            raise ValueError(f"{scene}: {gt_rows} GT rows for {vertices} vertices")
        print(f"verified {scene}: 200 RGB-D frames, {vertices:,} vertices, {faces:,} faces", flush=True)
    provenance_path = root / "bundle_provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        for scene, expected in provenance["mesh_sha256"].items():
            if sha256_file(root / scene / f"{scene}_mesh.ply") != expected:
                raise ValueError(f"{scene}: mesh differs from extracted bundle provenance")


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=repo.parent / "ov3d_work/downloads/OpenYOLO3D.zip")
    parser.add_argument("--out-root", type=Path, default=repo.parent / "data_replica")
    parser.add_argument("--verify", action="store_true", help="verify an existing extracted bundle only")
    args = parser.parse_args()
    if args.verify:
        verify_bundle(args.out_root)
    else:
        if args.out_root.exists():
            raise FileExistsError(f"{args.out_root} already exists; use --verify")
        download_archive(args.archive)
        extract_replica(args.archive, args.out_root)
        print(f"Replica bundle ready: {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
