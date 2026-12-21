"""Copy the three prepared OV3D examples, including linked assets, into a private Colab ZIP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ov3d_refine.config import load_config
from ov3d_refine.data.gt import load_gt
from ov3d_refine.data.scannet import geometry_identity, load_frameset


SCENES = {"scannet200": "scene0354_00", "replica": "room1", "scannetpp_v2": "f9f95681fd"}


def add_scene(archive: zipfile.ZipFile, config: Path, dataset: str, scene: str) -> None:
    cfg = load_config(config, dataset=dataset)
    root = Path(cfg["paths"]["prepared_root"])
    directory = root / scene
    meta = json.loads((directory / "meta.json").read_text())
    frames = load_frameset(scene, root)
    gt = load_gt(scene, root, cfg["data"]["vocabulary"])
    mesh = geometry_identity(directory / "mesh.ply")
    if (meta["scene_id"] != scene or meta.get("dataset", dataset) != dataset
            or gt.num_vertices != mesh["num_vertices"] or meta.get("mesh_sha256", mesh["sha256"]) != mesh["sha256"]):
        raise ValueError(f"{directory}: inconsistent scene, mesh or annotations")
    if (len(frames.frame_ids) != 64 or frames.frame_ids.tolist() != meta["frame_ids"]
            or frames.max_candidate_frames != 64 or frames.frame_stride is not None):
        raise ValueError(f"{directory}: prepare this scene with the default uniform 64-frame budget")

    # Keep the camera and mesh metadata, without paths back to the original machine.
    for key in ("source_root", "source_files", "mesh_path", "sens_path"):
        meta.pop(key, None)
    prefix = f"{dataset}/{scene}"
    archive.writestr(f"{dataset}/split.txt", scene + "\n")
    archive.writestr(f"{prefix}/meta.json", json.dumps(meta, indent=1) + "\n")
    assets = [directory / name for name in ("mesh.ply", "frame_ids.npy", "poses.npy")]
    # Copy only the annotations recorded by prepare, excluding unrelated local files.
    annotations = directory / "annotations"
    assets.extend(sorted(path for path in annotations.iterdir()
                         if f"annotations/{path.name}" in meta["linked_files"]))
    assets.extend(map(Path, frames.color_paths + frames.depth_paths))
    for path in assets:
        # ZipFile.write follows the links created by prepare.
        archive.write(path, f"{prefix}/{path.relative_to(directory).as_posix()}")
    print(dataset, scene, len(frames.frame_ids), "frames,", gt.num_vertices, "vertices")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/base.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "notebooks/ov3d-scenes.zip")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.out.parent, delete_on_close=False) as tmp:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for dataset, scene in SCENES.items():
                add_scene(archive, args.config, dataset, scene)
        tmp.close()
        Path(tmp.name).replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
