from __future__ import annotations

# Commonsense prior: how typical (0 rare .. 3 characteristic) each ScanNet200 class is in each room type. Written as
# language-model style world knowledge, independent of any annotation.
ROOMS = ('kitchen', 'bathroom', 'bedroom', 'living', 'office', 'meeting', 'laundry', 'hallway', 'storage', 'dining')
TYPICALITY: dict[str, str] = {
    'wall': '3333333333', 'floor': '3333333333', 'ceiling': '3333333333', 'chair': '2022331113', 'table': '2012231113',
    'door': '2322222322', 'couch': '0013111100', 'cabinet': '2211212121', 'shelf': '2122222232', 'desk': '0021320100',
    'office chair': '0011330000', 'bed': '0031000000', 'pillow': '0033100000', 'sink': '3300002000',
    'picture': '1123221212', 'window': '2222222122', 'toilet': '0300000000', 'bookshelf': '0022320010',
    'monitor': '0011330000', 'curtain': '1133121112', 'book': '0022320020', 'armchair': '0023210100',
    'coffee table': '0013110100', 'box': '1112212231', 'refrigerator': '3000100001', 'lamp': '0033200100',
    'kitchen cabinet': '3000001001', 'towel': '2310002000', 'clothes': '0130003020', 'tv': '0023120000',
    'nightstand': '0030000000', 'counter': '3200001000', 'dresser': '0030000010', 'stool': '2011211011',
    'cushion': '0023100000', 'plant': '1112211201', 'bathtub': '0300000000', 'end table': '0023100100',
    'dining table': '2000010003', 'keyboard': '0011330000', 'bag': '1122211211', 'backpack': '0022220100',
    'toilet paper': '0300000010', 'printer': '0010320000', 'tv stand': '0023010000', 'whiteboard': '0000330000',
    'blanket': '0033000010', 'shower curtain': '0300000000', 'trash can': '2222222222', 'closet': '0030000120',
    'stairs': '0001000300', 'microwave': '3000100000', 'stove': '3000000000', 'shoe': '0031001220',
    'computer tower': '0011320000', 'bottle': '2111211101', 'bin': '2111212221', 'ottoman': '0013100000',
    'bench': '0011121200', 'board': '0001331100', 'washing machine': '1100003000', 'mirror': '0331001100',
    'copier': '0000310000', 'basket': '1122102100', 'sofa chair': '0023210100', 'file cabinet': '0000320010',
    'fan': '1122210100', 'laptop': '0022330000', 'shower': '0300000000', 'paper': '0011330000',
    'person': '1111111111', 'paper towel dispenser': '2300001000', 'oven': '3000000000', 'blinds': '1122221111',
    'rack': '2111112131', 'plate': '3000000003', 'blackboard': '0000130000', 'piano': '0002010000',
    'suitcase': '0031000130', 'rail': '0100000300', 'radiator': '1222222211', 'recycling bin': '2000220110',
    'container': '2111112121', 'wardrobe': '0030000010', 'soap dispenser': '2300001000', 'telephone': '0011320000',
    'bucket': '1100003020', 'clock': '2122222211', 'stand': '1122221111', 'light': '2222222222',
    'laundry basket': '0120003010', 'pipe': '1200002020', 'clothes dryer': '0000003000', 'guitar': '0022100000',
    'toilet paper holder': '0300000000', 'seat': '0011121110', 'speaker': '0022210000', 'column': '0001112200',
    'bicycle': '0010000120', 'ladder': '0000001030', 'bathroom stall': '0300000000', 'shower wall': '0300000000',
    'cup': '2011210001', 'jacket': '0021101210', 'storage bin': '0021001030', 'coffee maker': '3000100000',
    'dishwasher': '3000000000', 'paper towel roll': '3100001000', 'machine': '1000201010', 'mat': '2211001200',
    'windowsill': '1122221111', 'bar': '1201001100', 'toaster': '3000000000', 'bulletin board': '1000221100',
    'ironing board': '0010003010', 'fireplace': '0003000000', 'soap dish': '1300000000',
    'kitchen counter': '3000000000', 'doorframe': '2222222222', 'toilet paper dispenser': '0300000000',
    'mini fridge': '1021300000', 'fire extinguisher': '1000111200', 'ball': '0021000010', 'hat': '0020000110',
    'shower curtain rod': '0300000000', 'water cooler': '1000210100', 'paper cutter': '0000310000',
    'tray': '2011100001', 'shower door': '0300000000', 'pillar': '0001112200', 'ledge': '1111111111',
    'toaster oven': '3000000000', 'mouse': '0011330000', 'toilet seat cover dispenser': '0300000000',
    'furniture': '1122221111', 'cart': '1000111110', 'storage container': '1021001030', 'scale': '0310000000',
    'tissue box': '0222210000', 'light switch': '2222222222', 'crate': '0010001030', 'power outlet': '2222222222',
    'decoration': '1122211111', 'sign': '1100221200', 'projector': '0001030000', 'closet door': '0030000110',
    'vacuum cleaner': '0011001120', 'candle': '0022000001', 'plunger': '0300000000', 'stuffed animal': '0031000000',
    'headphones': '0011300000', 'dish rack': '3000000000', 'broom': '1000002020', 'guitar case': '0021000010',
    'range hood': '3000000000', 'dustpan': '1000002020', 'hair dryer': '0310000000', 'water bottle': '1011220000',
    'handicap bar': '0300000000', 'purse': '0021100100', 'vent': '1222222211', 'shower floor': '0300000000',
    'water pitcher': '2000100001', 'mailbox': '0000200200', 'bowl': '3000000002', 'paper bag': '2011100010',
    'alarm clock': '0030000000', 'music stand': '0001020000', 'projector screen': '0000030000',
    'divider': '0000320100', 'laundry detergent': '0000003000', 'bathroom counter': '0300000000',
    'object': '1111111111', 'bathroom vanity': '0300000000', 'closet wall': '0020000020',
    'laundry hamper': '0120003000', 'bathroom stall door': '0300000000', 'ceiling light': '1111111111',
    'trash bin': '2222222222', 'dumbbell': '0021000010', 'stair rail': '0000000300', 'tube': '1100111110',
    'bathroom cabinet': '0300000000', 'cd case': '0012100000', 'closet rod': '0010000020',
    'coffee kettle': '3000100000', 'structure': '1111111111', 'shower head': '0300000000',
    'keyboard piano': '0012010000', 'case of water bottles': '1000100020', 'coat rack': '0011101200',
    'storage organizer': '0121101020', 'folded chair': '0000120020', 'fire alarm': '1111111111',
    'power strip': '0011220000', 'calendar': '1011200000', 'poster': '0022211100', 'potted plant': '1012211101',
    'luggage': '0021000120', 'mattress': '0030000010',
    # Remaining Replica and ScanNet++ class names, written the same way from the names alone.
    'sofa': '0013111100', 'camera': '0012210010', 'cloth': '1221003011', 'comforter': '0030000010',
    'desk-organizer': '0011310000', 'indoor-plant': '1112211201', 'panel': '1111111111',
    'plant-stand': '0012110100', 'pot': '2012110101', 'sculpture': '0012111201', 'switch': '2222222222',
    'tablet': '0022310000', 'tissue-paper': '0222210000', 'tv-screen': '0023120000', 'tv-stand': '0023010000',
    'vase': '1012111102', 'wall-plug': '2222222222', 'rug': '1123101201', 'ceiling lamp': '2222222222',
    'storage cabinet': '1111111131', 'window frame': '2222222122', 'heater': '1222222211',
    'electrical duct': '1111211121', 'painting': '1123221212', 'shoes': '0031001220', 'socket': '2222222222',
    'shoe rack': '0021000220', 'file folder': '0011330010', 'blind rail': '1122221111', 'plant pot': '1012211101',
    'exhaust fan': '3300001000', 'coat hanger': '0021101200', 'table lamp': '0033200100',
    'air vent': '1222222211', 'clothes hanger': '0030003020', 'kettle': '3000100000',
    'smoke detector': '1111111111', 'slippers': '0130000100', 'cutting board': '3000000000',
    'paper towel': '3100001000', 'pan': '3000000000', 'tap': '3300002000', 'jar': '3000100011',
    'binder': '0011330010', 'whiteboard eraser': '0000330000', 'toilet brush': '0300000000',
    'spray bottle': '2200002010', 'stapler': '0000320000', 'marker': '0000330000',
}

_EPS = 0.3


def room_likelihood(class_names: list[str]) -> "np.ndarray":
    """P(class | room) table (classes x rooms) from TYPICALITY (unknown classes are uniform)."""
    import numpy as np

    typ = np.array([[int(ch) for ch in TYPICALITY.get(name, "1" * len(ROOMS))] for name in class_names], np.float64)
    lik = typ + _EPS
    return lik / lik.sum(axis=0, keepdims=True)
