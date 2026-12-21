from __future__ import annotations

import numpy as np


VALID_CLASS_IDS_20 = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39,
)

CLASS_LABELS_20 = (
    'wall', 'floor', 'cabinet', 'bed', 'chair', 'sofa', 'table', 'door', 'window', 'bookshelf', 'picture', 'counter',
    'desk', 'curtain', 'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'otherfurniture',
)

VALID_CLASS_IDS_200 = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 29, 31, 32, 33, 34, 35,
    36, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 82, 84, 86, 87, 88, 89, 90, 93, 95, 96, 97, 98, 99, 100, 101, 102,
    103, 104, 105, 106, 107, 110, 112, 115, 116, 118, 120, 121, 122, 125, 128, 130, 131, 132, 134, 136, 138, 139, 140,
    141, 145, 148, 154, 155, 156, 157, 159, 161, 163, 165, 166, 168, 169, 170, 177, 180, 185, 188, 191, 193, 195, 202,
    208, 213, 214, 221, 229, 230, 232, 233, 242, 250, 261, 264, 276, 283, 286, 300, 304, 312, 323, 325, 331, 342, 356,
    370, 392, 395, 399, 408, 417, 488, 540, 562, 570, 572, 581, 609, 748, 776, 1156, 1163, 1164, 1165, 1166, 1167,
    1168, 1169, 1170, 1171, 1172, 1173, 1174, 1175, 1176, 1178, 1179, 1180, 1181, 1182, 1183, 1184, 1185, 1186, 1187,
    1188, 1189, 1190, 1191,
)

CLASS_LABELS_200 = (
    'wall', 'chair', 'floor', 'table', 'door', 'couch', 'cabinet', 'shelf', 'desk', 'office chair', 'bed', 'pillow',
    'sink', 'picture', 'window', 'toilet', 'bookshelf', 'monitor', 'curtain', 'book', 'armchair', 'coffee table',
    'box', 'refrigerator', 'lamp', 'kitchen cabinet', 'towel', 'clothes', 'tv', 'nightstand', 'counter', 'dresser',
    'stool', 'cushion', 'plant', 'ceiling', 'bathtub', 'end table', 'dining table', 'keyboard', 'bag', 'backpack',
    'toilet paper', 'printer', 'tv stand', 'whiteboard', 'blanket', 'shower curtain', 'trash can', 'closet', 'stairs',
    'microwave', 'stove', 'shoe', 'computer tower', 'bottle', 'bin', 'ottoman', 'bench', 'board', 'washing machine',
    'mirror', 'copier', 'basket', 'sofa chair', 'file cabinet', 'fan', 'laptop', 'shower', 'paper', 'person',
    'paper towel dispenser', 'oven', 'blinds', 'rack', 'plate', 'blackboard', 'piano', 'suitcase', 'rail', 'radiator',
    'recycling bin', 'container', 'wardrobe', 'soap dispenser', 'telephone', 'bucket', 'clock', 'stand', 'light',
    'laundry basket', 'pipe', 'clothes dryer', 'guitar', 'toilet paper holder', 'seat', 'speaker', 'column',
    'bicycle', 'ladder', 'bathroom stall', 'shower wall', 'cup', 'jacket', 'storage bin', 'coffee maker',
    'dishwasher', 'paper towel roll', 'machine', 'mat', 'windowsill', 'bar', 'toaster', 'bulletin board',
    'ironing board', 'fireplace', 'soap dish', 'kitchen counter', 'doorframe', 'toilet paper dispenser',
    'mini fridge', 'fire extinguisher', 'ball', 'hat', 'shower curtain rod', 'water cooler', 'paper cutter', 'tray',
    'shower door', 'pillar', 'ledge', 'toaster oven', 'mouse', 'toilet seat cover dispenser', 'furniture', 'cart',
    'storage container', 'scale', 'tissue box', 'light switch', 'crate', 'power outlet', 'decoration', 'sign',
    'projector', 'closet door', 'vacuum cleaner', 'candle', 'plunger', 'stuffed animal', 'headphones', 'dish rack',
    'broom', 'guitar case', 'range hood', 'dustpan', 'hair dryer', 'water bottle', 'handicap bar', 'purse', 'vent',
    'shower floor', 'water pitcher', 'mailbox', 'bowl', 'paper bag', 'alarm clock', 'music stand', 'projector screen',
    'divider', 'laundry detergent', 'bathroom counter', 'object', 'bathroom vanity', 'closet wall', 'laundry hamper',
    'bathroom stall door', 'ceiling light', 'trash bin', 'dumbbell', 'stair rail', 'tube', 'bathroom cabinet',
    'cd case', 'closet rod', 'coffee kettle', 'structure', 'shower head', 'keyboard piano', 'case of water bottles',
    'coat rack', 'storage organizer', 'folded chair', 'fire alarm', 'power strip', 'calendar', 'poster',
    'potted plant', 'luggage', 'mattress',
)

HEAD_CATS_SCANNET_200 = (
    'tv stand', 'curtain', 'blinds', 'shower curtain', 'bookshelf', 'tv', 'kitchen cabinet', 'pillow', 'lamp',
    'dresser', 'monitor', 'object', 'ceiling', 'board', 'stove', 'closet wall', 'couch', 'office chair',
    'kitchen counter', 'shower', 'closet', 'doorframe', 'sofa chair', 'mailbox', 'nightstand', 'washing machine',
    'picture', 'book', 'sink', 'recycling bin', 'table', 'backpack', 'shower wall', 'toilet', 'copier', 'counter',
    'stool', 'refrigerator', 'window', 'file cabinet', 'chair', 'wall', 'plant', 'coffee table', 'stairs', 'armchair',
    'cabinet', 'bathroom vanity', 'bathroom stall', 'mirror', 'blackboard', 'trash can', 'stair rail', 'box', 'towel',
    'door', 'clothes', 'whiteboard', 'bed', 'floor', 'bathtub', 'desk', 'wardrobe', 'clothes dryer', 'radiator',
    'shelf',
)

COMMON_CATS_SCANNET_200 = (
    'cushion', 'end table', 'dining table', 'keyboard', 'bag', 'toilet paper', 'printer', 'blanket', 'microwave',
    'shoe', 'computer tower', 'bottle', 'bin', 'ottoman', 'bench', 'basket', 'fan', 'laptop', 'person',
    'paper towel dispenser', 'oven', 'rack', 'piano', 'suitcase', 'rail', 'container', 'telephone', 'stand', 'light',
    'laundry basket', 'pipe', 'seat', 'column', 'bicycle', 'ladder', 'jacket', 'storage bin', 'coffee maker',
    'dishwasher', 'machine', 'mat', 'windowsill', 'bulletin board', 'fireplace', 'mini fridge', 'water cooler',
    'shower door', 'pillar', 'ledge', 'furniture', 'cart', 'decoration', 'closet door', 'vacuum cleaner', 'dish rack',
    'range hood', 'projector screen', 'divider', 'bathroom counter', 'laundry hamper', 'bathroom stall door',
    'ceiling light', 'trash bin', 'bathroom cabinet', 'structure', 'storage organizer', 'potted plant', 'mattress',
)

TAIL_CATS_SCANNET_200 = (
    'paper', 'plate', 'soap dispenser', 'bucket', 'clock', 'guitar', 'toilet paper holder', 'speaker', 'cup',
    'paper towel roll', 'bar', 'toaster', 'ironing board', 'soap dish', 'toilet paper dispenser', 'fire extinguisher',
    'ball', 'hat', 'shower curtain rod', 'paper cutter', 'tray', 'toaster oven', 'mouse',
    'toilet seat cover dispenser', 'storage container', 'scale', 'tissue box', 'light switch', 'crate',
    'power outlet', 'sign', 'projector', 'candle', 'plunger', 'stuffed animal', 'headphones', 'broom', 'guitar case',
    'dustpan', 'hair dryer', 'water bottle', 'handicap bar', 'purse', 'vent', 'shower floor', 'water pitcher', 'bowl',
    'paper bag', 'alarm clock', 'music stand', 'laundry detergent', 'dumbbell', 'tube', 'cd case', 'closet rod',
    'coffee kettle', 'shower head', 'keyboard piano', 'case of water bottles', 'coat rack', 'folded chair',
    'fire alarm', 'power strip', 'calendar', 'poster', 'luggage',
)

CLASS_IDS_200_TRAIN_ONLY = (
    121, 221, 286, 331, 399, 572, 581, 1174, 1178, 1183, 1190,
)
# ScanNet/ScanNet, BenchmarkScripts/ScanNet200/scannet200_splits.py.
SCANNET200_VALIDATION_IDS = tuple(i for i in VALID_CLASS_IDS_200 if i not in CLASS_IDS_200_TRAIN_ONLY)


# Replica's native semantic IDs in the standard eight-scene evaluation bundle.
# Sources: concept-graphs/concept-graphs, conceptgraph/dataset/replica_constants.py;
# aminebdj/OpenYOLO3D, evaluate/replica/eval_semantic_instance.py.
VALID_CLASS_IDS_REPLICA_51 = (
    3, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22, 23, 26, 29, 31, 34, 35, 37, 40, 44, 47, 52,
    54, 56, 59, 60, 61, 62, 63, 64, 65, 70, 71, 76, 78, 79, 80, 82, 83, 87, 88, 91, 92, 93, 95, 97, 98,
)

CLASS_LABELS_REPLICA_51 = (
    'basket', 'bed', 'bench', 'bin', 'blanket', 'blinds', 'book', 'bottle', 'box', 'bowl', 'camera', 'cabinet',
    'candle', 'chair', 'clock', 'cloth', 'comforter', 'cushion', 'ceiling', 'desk', 'desk-organizer', 'door',
    'floor', 'indoor-plant', 'lamp', 'monitor', 'nightstand', 'panel', 'picture', 'pillar', 'pillow', 'pipe',
    'plant-stand', 'plate', 'pot', 'sculpture', 'shelf', 'sofa', 'stool', 'switch', 'table', 'tablet',
    'tissue-paper', 'tv-screen', 'tv-stand', 'vase', 'vent', 'wall', 'wall-plug', 'window', 'rug',
)

# Official v2 metadata/semantic_benchmark/top100.txt, in file order.
# SHA256: 8f00b019605fd4268ab4a52b197b3628988c952f331f9d63974c5979ee3acc2a
# Reference toolbox: scannetpp/scannetpp@21ba1dc724e0d09c6a1f72b0d63944f5363eb675.
SCANNETPP_TOOLBOX_COMMIT = "21ba1dc724e0d09c6a1f72b0d63944f5363eb675"
VALID_CLASS_IDS_SCANNETPP_100 = tuple(range(100))
CLASS_LABELS_SCANNETPP_100 = (
    'wall', 'ceiling', 'floor', 'table', 'door', 'ceiling lamp', 'cabinet', 'blinds', 'curtain', 'chair',
    'storage cabinet', 'office chair', 'bookshelf', 'whiteboard', 'window', 'box', 'window frame', 'monitor',
    'shelf', 'doorframe', 'pipe', 'heater', 'kitchen cabinet', 'sofa', 'windowsill', 'bed', 'shower wall',
    'trash can', 'book', 'plant', 'blanket', 'tv', 'computer tower', 'kitchen counter', 'refrigerator',
    'jacket', 'electrical duct', 'sink', 'bag', 'picture', 'pillow', 'towel', 'suitcase', 'backpack', 'crate',
    'keyboard', 'rack', 'toilet', 'paper', 'printer', 'poster', 'painting', 'microwave', 'board', 'shoes',
    'socket', 'bottle', 'bucket', 'cushion', 'basket', 'shoe rack', 'telephone', 'file folder', 'cloth',
    'blind rail', 'laptop', 'plant pot', 'exhaust fan', 'cup', 'coat hanger', 'light switch', 'speaker',
    'table lamp', 'air vent', 'clothes hanger', 'kettle', 'smoke detector', 'container', 'power strip',
    'slippers', 'paper bag', 'mouse', 'cutting board', 'toilet paper', 'paper towel', 'pot', 'clock', 'pan',
    'tap', 'jar', 'soap dispenser', 'binder', 'bowl', 'tissue box', 'whiteboard eraser', 'toilet brush',
    'spray bottle', 'headphones', 'stapler', 'marker',
)
# The complement of official top100_instance.txt (84 names). Instance IDs retain
# their semantic IDs; they are not renumbered to 0..83.
SCANNETPP_INSTANCE_EXCLUDED_IDS = (0, 1, 2, 16, 19, 20, 24, 26, 33, 36, 48, 53, 63, 64, 73, 74)

VOCABULARIES = ("scannet20", "scannet200", "replica51", "scannetpp100")

LABEL_SPACE = {"scannet20": "nyu40", "scannet200": "scannet", "replica51": "replica",
               "scannetpp100": "scannetpp"}


INSTANCE_EXCLUDED_IDS = {"scannet20": (1, 2), "scannet200": (1, 3), "replica51": (31, 40, 93),
                         "scannetpp100": SCANNETPP_INSTANCE_EXCLUDED_IDS}


def _check(name: str) -> str:
    if name not in VOCABULARIES:
        raise ValueError(f"unknown vocabulary {name!r}; expected one of {VOCABULARIES}")
    return name


def validate_custom_classes(classes: list[str]) -> list[str]:
    if not isinstance(classes, list) or not classes:
        raise ValueError("data.custom_classes must be a nonempty list of class names")
    names, seen = [], set()
    for value in classes:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("custom class names must be nonempty strings")
        name = value.strip()
        identity = " ".join(name.split()).casefold()
        if identity in seen:
            raise ValueError(f"duplicate custom class name: {name!r}")
        seen.add(identity)
        names.append(name)
    return names


def get_vocabulary(name: str, custom_classes: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    if custom_classes is not None:
        _check(name)  # the base vocabulary still selects the prepared dataset layout
        names = validate_custom_classes(custom_classes)
        return np.arange(len(names), dtype=np.int64), names
    ids, names = {"scannet20": (VALID_CLASS_IDS_20, CLASS_LABELS_20),
                  "scannet200": (VALID_CLASS_IDS_200, CLASS_LABELS_200),
                  "replica51": (VALID_CLASS_IDS_REPLICA_51, CLASS_LABELS_REPLICA_51),
                  "scannetpp100": (VALID_CLASS_IDS_SCANNETPP_100, CLASS_LABELS_SCANNETPP_100)}[_check(name)]
    return np.asarray(ids, dtype=np.int64), list(names)


def get_instance_classes(name: str, custom_classes: list[str] | None = None, *,
                         scannetpp_instance_classes: int = 84) -> tuple[np.ndarray, list[str]]:
    if custom_classes is not None or (name == "scannetpp100" and scannetpp_instance_classes == 100):
        return get_vocabulary(name, custom_classes)
    ids, names = get_vocabulary(name)
    keep = ~np.isin(ids, INSTANCE_EXCLUDED_IDS[name])
    return ids[keep], [n for n, k in zip(names, keep) if k]


def get_semantic_eval_ids(name: str) -> np.ndarray:
    if name == "scannet200":
        return np.asarray(SCANNET200_VALIDATION_IDS, dtype=np.int64)
    return get_vocabulary(name)[0]


def get_class_splits(name: str) -> dict[str, np.ndarray]:
    if _check(name) != "scannet200":
        return {}
    name_to_id = dict(zip(CLASS_LABELS_200, VALID_CLASS_IDS_200))
    return {split: np.asarray([name_to_id[n] for n in cats], dtype=np.int64)
            for split, cats in (("head", HEAD_CATS_SCANNET_200), ("common", COMMON_CATS_SCANNET_200),
                                ("tail", TAIL_CATS_SCANNET_200))}
