"""Paths and source-file links for prepared inference/evaluation bundles."""
from __future__ import annotations

import os
from pathlib import Path


def prepared_asset(prepared_root: str | Path, scene_id: str, relative_path: str) -> Path:
    """Return a prepared path without resolving its symlink to the raw layout."""
    path = Path(prepared_root) / scene_id / relative_path
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}: missing prepared file or broken source link; rerun prepare with the "
            "required source files available (linked source files must remain in place)")
    return path


def link_scene_assets(scene_id: str, raw_root: str | Path, out_dir: str | Path,
                      vocabulary: str = "scannet200", *, label_tsv: str | Path | None = None,
                      mesh_suffix: str | None = None) -> dict:
    """Link the mesh and available GT files into one prepared scene directory.

    GT is optional so unannotated scenes can still be prepared for inference.
    Missing evaluation inputs are recorded for the prepare report and metadata.
    """
    from .scannet import resolve_mesh_path

    root, output = Path(raw_root), Path(out_dir)
    suffix = mesh_suffix or ("_mesh.ply" if vocabulary == "replica51" else "_vh_clean_2.ply")
    mesh = resolve_mesh_path(scene_id, root, suffix, vocabulary=vocabulary).resolve()
    if not mesh.is_file():
        raise FileNotFoundError(f"required source mesh missing: {mesh}")
    if output.resolve() == mesh.parent or mesh.parent in output.resolve().parents:
        raise ValueError(f"{output}: prepared output must be outside the source mesh directory")

    files = {"mesh.ply": mesh}
    optional = set()
    if vocabulary == "replica51":
        files["annotations/instances.txt"] = root / "ground_truth" / f"{scene_id}.txt"
    elif vocabulary == "scannetpp100":
        scans = mesh.parent
        for name in ("segments.json", "segments_anno.json", "mesh_aligned_0.05_mask.txt"):
            files[f"annotations/{name}"] = scans / name
        for name in ("top100.txt", "top100_instance.txt", "map_benchmark.csv"):
            files[f"annotations/{name}"] = root / "metadata" / "semantic_benchmark" / name
        split = "annotations/nvs_sem_val.txt"
        files[split] = root / "splits" / "nvs_sem_val.txt"
        optional.add(split)
    else:
        files.update({
            "annotations/segments.json": mesh.parent / f"{scene_id}_vh_clean_2.0.010000.segs.json",
            "annotations/aggregation.json": mesh.parent / f"{scene_id}.aggregation.json",
            "annotations/labels.tsv": Path(label_tsv) if label_tsv is not None else root / "scannetv2-labels.combined.tsv",
        })

    # Validate destinations before changing any links. Never replace copied or
    # user-created files with symlinks during an incremental preparation.
    for relative in files:
        target = output / relative
        if target.exists() and not target.is_symlink():
            raise FileExistsError(f"{target}: refusing to replace a non-symlink prepared asset")

    linked, missing = [], []
    for relative, source in files.items():
        target = output / relative
        source = source.resolve()
        if not source.is_file():
            if target.is_symlink():
                target.unlink()
            if relative not in optional:
                missing.append(relative)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink() and target.readlink() == source:
            linked.append(relative)
            continue
        temporary = target.with_name(f".{target.name}.link-{os.getpid()}")
        temporary.unlink(missing_ok=True)
        try:
            temporary.symlink_to(source)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        linked.append(relative)
    return {"linked_files": linked, "missing_evaluation_files": missing}
