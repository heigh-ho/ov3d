"""Export saved scene predictions without loading models or unpacking all masks at once."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..artifacts import DATASETS, export_scene_artifacts
from ..config import config_hash
from ..data.gt import scannetpp_evaluation_mask
from ..data.prepared import prepared_asset
from ..data.scannet import geometry_identity
from ..predictions import read_output_task, read_partition, read_region_masks


def export_saved_scene(scene_dir: str | Path, cfg: dict, out_root: str | Path) -> Path:
    scene_dir = Path(scene_dir)
    task = cfg["inference"]["task"]
    if task not in ("all", "instance-top1"):
        raise ValueError("saved artifact export requires inference.task=all or instance-top1")
    vocabulary = cfg["data"]["vocabulary"]
    dataset = DATASETS[vocabulary]
    out_dir = Path(out_root) / dataset / scene_dir.name
    mesh_path = prepared_asset(cfg["paths"]["prepared_root"], scene_dir.name, "mesh.ply")
    metadata = {"source_scene_dir": str(scene_dir.resolve()), "config_hash": config_hash(cfg)}
    for name in ("scene_info", "timing"):
        path = scene_dir / f"{name}.json"
        if path.is_file():
            metadata[name] = json.loads(path.read_text())
    recorded_classes = metadata.get("scene_info", {}).get("run", {}).get("custom_classes")
    if recorded_classes != cfg["data"]["custom_classes"]:
        raise ValueError(f"{scene_dir.name}: export requires the original custom classes in their original order")
    recorded = metadata.get("scene_info", {}).get("context", {}).get("geometry", {})
    if recorded.get("sha256") and geometry_identity(mesh_path)["sha256"] != recorded["sha256"]:
        raise ValueError(f"{scene_dir.name}: prepared mesh differs from the prediction geometry; "
                         "export requires the original mesh in its original vertex order")
    instance_path = scene_dir / "instance_predictions" / "instances.npz"
    semantic_path = scene_dir / "semantic_predictions.npz"
    sem_labels = sem_observed = None
    if task == "all":
        with np.load(semantic_path, allow_pickle=False) as sem:
            if read_output_task(sem, semantic_path) != task:
                raise ValueError(f"{semantic_path}: output_task must identify {task}")
            sem_labels, sem_observed = sem["labels"], sem["observed"]
    with np.load(instance_path, allow_pickle=False) as inst:
        if read_output_task(inst, instance_path) != task:
            raise ValueError(f"{instance_path}: output_task must identify {task}")
        point_to_leaf, num_leaves = read_partition(scene_dir / "partition.npz")
        masks = read_region_masks(inst, instance_path, point_to_leaf, num_leaves)
        eval_mask = None
        if vocabulary == "scannetpp100":
            mask_path = mesh_path.parent / "annotations" / "mesh_aligned_0.05_mask.txt"
            if mask_path.is_file():
                eval_mask = scannetpp_evaluation_mask(mask_path, masks.num_vertices)
        export_scene_artifacts(
            out_dir, scene_id=scene_dir.name, vocabulary=vocabulary, mesh_path=mesh_path,
            masks_packed=masks.packed(), num_vertices=masks.num_vertices,
            final_instance_count=inst.get("final_instance_count"), eval_mask=eval_mask,
            labels=inst["labels"], scores=inst["scores"], sem_labels=sem_labels,
            sem_observed=sem_observed, metadata=metadata,
            custom_classes=cfg["data"]["custom_classes"],
            scannetpp_instance_classes=cfg["data"]["scannetpp_instance_classes"])
    return out_dir
