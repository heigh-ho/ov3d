from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .labels import LABEL_SPACE, SCANNETPP_TOOLBOX_COMMIT, get_instance_classes, get_vocabulary
from .scannet import geometry_identity


@dataclass
class GroundTruth:
    scene_id: str
    vocabulary: str
    semantic: np.ndarray
    instance: np.ndarray


    object_id: np.ndarray
    nyu40: np.ndarray | None = None
    scannet_id: np.ndarray | None = None
    semantic_multilabel: np.ndarray | None = None
    eval_mask: np.ndarray | None = None
    provenance: dict | None = None

    @property
    def num_vertices(self) -> int:
        return int(self.semantic.shape[0])

    def instance_ids(self, vocabulary: str) -> np.ndarray:
        if LABEL_SPACE[vocabulary] in ("replica", "scannetpp"):
            if self.vocabulary != vocabulary:
                raise ValueError(f"cannot map {self.vocabulary} GT to {vocabulary}")
            return self.instance
        label = self.nyu40 if LABEL_SPACE[vocabulary] == "nyu40" else self.scannet_id
        if label is None:
            raise ValueError(f"{self.scene_id}: no {LABEL_SPACE[vocabulary]} labels in {self.vocabulary} GT")
        return np.where(self.object_id > 0, label * 1000 + self.object_id, 0)


@lru_cache(maxsize=4)
def read_label_map(label_tsv: str) -> dict[str, tuple[int, int]]:
    with open(label_tsv, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    out: dict[str, tuple[int, int]] = {}
    for r in rows:
        out.setdefault(r["raw_category"], (int(r["id"]), int(r["nyu40id"])))
    return out


def load_gt(scene_id: str, prepared_root: str | Path, vocabulary: str, *,
            scannetpp_instance_classes: int = 84) -> GroundTruth:
    from .prepared import prepared_asset

    if vocabulary == "replica51":
        return _load_replica_gt(scene_id, prepared_root, vocabulary)
    if vocabulary == "scannetpp100":
        return _load_scannetpp_gt(scene_id, prepared_root, vocabulary, scannetpp_instance_classes)
    segments = prepared_asset(prepared_root, scene_id, "annotations/segments.json")
    aggregation = prepared_asset(prepared_root, scene_id, "annotations/aggregation.json")
    label_tsv = prepared_asset(prepared_root, scene_id, "annotations/labels.tsv")
    seg = np.asarray(json.loads(segments.read_text())["segIndices"], dtype=np.int64)
    groups = json.loads(aggregation.read_text())["segGroups"]
    label_map = read_label_map(str(label_tsv))


    seg_to_group: dict[int, int] = {}
    for gi, g in enumerate(groups):
        for s in g["segments"]:
            seg_to_group[int(s)] = gi
    useg, inv = np.unique(seg, return_inverse=True)
    vert_group = np.asarray([seg_to_group.get(int(s), -1) for s in useg], dtype=np.int64)[inv]

    g_obj = np.asarray([g["objectId"] + 1 for g in groups] + [0], dtype=np.int64)
    g_sid = np.asarray([label_map[g["label"]][0] for g in groups] + [0], dtype=np.int64)
    g_nyu = np.asarray([label_map[g["label"]][1] for g in groups] + [0], dtype=np.int64)
    object_id, scannet_id, nyu40 = g_obj[vert_group], g_sid[vert_group], g_nyu[vert_group]

    label = nyu40 if LABEL_SPACE[vocabulary] == "nyu40" else scannet_id
    class_ids, _ = get_vocabulary(vocabulary)
    semantic = np.where((object_id > 0) & np.isin(label, class_ids), label, -1)
    instance = np.where(object_id > 0, label * 1000 + object_id, 0)
    return GroundTruth(scene_id=scene_id, vocabulary=vocabulary, semantic=semantic, instance=instance,
                       object_id=object_id, nyu40=nyu40, scannet_id=scannet_id)


def _load_replica_gt(scene_id: str, prepared_root: str | Path, vocabulary: str) -> GroundTruth:
    from .prepared import prepared_asset

    path = prepared_asset(prepared_root, scene_id, "annotations/instances.txt")
    encoded = np.loadtxt(path, dtype=np.int64, ndmin=1)
    if encoded.ndim != 1 or not encoded.size or (encoded < 0).any():
        raise ValueError(f"{path}: expected one nonnegative encoded instance ID per vertex")
    ids, _ = get_vocabulary(vocabulary)
    label = encoded // 1000
    semantic = np.where(np.isin(label, ids), label, -1)
    return GroundTruth(scene_id=scene_id, vocabulary=vocabulary, semantic=semantic, instance=encoded,
                       object_id=np.where(encoded > 0, encoded % 1000, 0))


def read_scannetpp_label_map(path: str | Path) -> dict[str, str | None]:
    """Official semantic CSV mapping: empty means identity, 'None' means ignore."""
    with Path(path).open(newline="") as stream:
        rows = csv.DictReader(stream)
        if not {"class", "semantic_map_to"}.issubset(rows.fieldnames or ()):
            raise ValueError(f"{path}: expected class and semantic_map_to columns")
        return {row["class"]: (None if row["semantic_map_to"] == "None"
                               else row["semantic_map_to"] or row["class"]) for row in rows}


def validate_scannetpp_metadata(prepared_root: str | Path, scene_id: str) -> dict[str, Path]:
    from .prepared import prepared_asset

    paths = {name: prepared_asset(prepared_root, scene_id, f"annotations/{name}")
             for name in ("top100.txt", "top100_instance.txt", "map_benchmark.csv")}
    _, semantic_names = get_vocabulary("scannetpp100")
    instance_ids, instance_names = get_instance_classes("scannetpp100")
    if len(semantic_names) != 100 or len(instance_names) != 84 or 0 in instance_ids:
        raise ValueError("invalid bundled ScanNet++ 100/84 class protocol")
    for filename, expected in (("top100.txt", semantic_names), ("top100_instance.txt", instance_names)):
        actual = paths[filename].read_text().splitlines()
        if actual != expected:
            raise ValueError(f"{paths[filename]} differs from the bundled ScanNet++ v2 benchmark class order")
    return paths


def _scannetpp_vertex_labels(segments: np.ndarray, groups: list[dict], label_map: dict[str, str | None],
                             scannetpp_instance_classes: int = 84
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Mirror pinned toolbox GetLabelsOnVertices and prepare_semantic_gt.

    Semantic GT keeps three annotation slots. Instance GT selects the smallest
    accepted group (including stuff). The official 84-class exporter ignores
    group zero. In the 100-class extension, number groups from one so that
    even a first group of class zero (wall) is distinct from void.
    """
    _, names = get_vocabulary("scannetpp100")
    name_to_id = {name: i for i, name in enumerate(names)}
    instance_ids, _ = get_instance_classes("scannetpp100", scannetpp_instance_classes=scannetpp_instance_classes)
    # Every vertex in a segment receives the same annotation slots. Resolve them
    # once per segment, weighting group sizes by the number of accepted vertices.
    unique_segments, inverse, counts = np.unique(segments, return_inverse=True, return_counts=True)
    n = len(unique_segments)
    labels = np.full((n, 3), -1, np.int64)
    used = np.zeros(n, np.int8)
    best_size = np.full(n, np.iinfo(np.int64).max, np.int64)
    scalar = np.full(n, -1, np.int64)
    objects = np.zeros(n, np.int64)
    for group_index, group in enumerate(groups, start=1 if scannetpp_instance_classes == 100 else 0):
        label = name_to_id.get(label_map.get(group["label"]), -1)
        if label < 0:
            continue
        requested = np.unique(group["segments"])
        positions = np.searchsorted(unique_segments, requested)
        present = positions < n
        positions = positions[present]
        matched = positions[(unique_segments[positions] == requested[present]) & (used[positions] < 3)]
        if not len(matched):
            continue
        slot = used[matched]
        labels[matched, slot] = label
        used[matched] += 1
        group_size = counts[matched].sum()
        smaller = matched[group_size < best_size[matched]]
        best_size[smaller] = group_size
        scalar[smaller] = label
        objects[smaller] = group_index if label in instance_ids else 0
    valid = objects > 0
    if (objects[valid] >= 1000).any():
        raise ValueError("ScanNet++ instance group indices must be <1000 for official class*1000+instance encoding")
    encoded = np.where(valid, scalar * 1000 + objects, 0)
    return scalar[inverse], labels[inverse], encoded[inverse], objects[inverse]


def scannetpp_evaluation_mask(path: Path, num_vertices: int) -> np.ndarray:
    """Vertices kept by the ScanNet++ evaluator after anonymization."""
    ignored = np.asarray([int(value) for value in path.read_text().split()], np.int64)
    if ((ignored < 0) | (ignored >= num_vertices)).any():
        raise ValueError(f"{path}: anonymized vertex index outside mesh")
    keep = np.ones(num_vertices, bool)
    keep[ignored] = False
    return keep


def _load_scannetpp_gt(scene_id: str, prepared_root: str | Path, vocabulary: str,
                       scannetpp_instance_classes: int) -> GroundTruth:
    from .prepared import prepared_asset

    metadata = validate_scannetpp_metadata(prepared_root, scene_id)
    paths = {name: prepared_asset(prepared_root, scene_id, f"annotations/{filename}")
             for name, filename in (("segments", "segments.json"), ("annotations", "segments_anno.json"),
                                    ("anonymized_vertices", "mesh_aligned_0.05_mask.txt"))}
    paths.update(metadata)
    segments = np.asarray(json.loads(paths["segments"].read_text())["segIndices"], np.int64)
    if segments.ndim != 1 or not len(segments):
        raise ValueError(f"{paths['segments']}: expected a nonempty segment ID vector")
    groups = json.loads(paths["annotations"].read_text())["segGroups"]
    scalar, multiple, instance, objects = _scannetpp_vertex_labels(
        segments, groups, read_scannetpp_label_map(metadata["map_benchmark.csv"]), scannetpp_instance_classes)
    keep = scannetpp_evaluation_mask(paths["anonymized_vertices"], len(segments))
    provenance = {"toolbox_commit": SCANNETPP_TOOLBOX_COMMIT,
                  "sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()},
                  "geometry": geometry_identity(prepared_asset(prepared_root, scene_id, "mesh.ply")),
                  "semantic_gt": "up to three annotation labels in original group order",
                  "instance_gt": "smallest accepted group; original group index; group zero ignored"}
    if scannetpp_instance_classes == 100:
        provenance["instance_gt"] = "100-class extension; smallest accepted group; one-based group index"
    split = Path(prepared_root) / scene_id / "annotations" / "nvs_sem_val.txt"
    if split.is_file():
        provenance["sha256"]["validation_split"] = hashlib.sha256(split.read_bytes()).hexdigest()
    return GroundTruth(scene_id, vocabulary, scalar, instance, objects,
                       semantic_multilabel=multiple, eval_mask=keep, provenance=provenance)
