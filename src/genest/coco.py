"""COCO helpers: read a source folder's JSON, write derived COCO JSONs and YOLO-seg labels."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CATEGORIES = [{"id": 1, "name": "Crypt", "supercategory": "crypt"},
              {"id": 2, "name": "Gland", "supercategory": "crypt"}]
CAT_ID = {"Crypt": 1, "Gland": 2}
YOLO_CLASS = {"Crypt": 0, "Gland": 1}


def load_source(path):
    """-> (images list, {image_id: [annotations]}, {category_id: name})."""
    J = json.loads(Path(path).read_text())
    cats = {c["id"]: c["name"] for c in J["categories"]}
    anns = defaultdict(list)
    for a in J["annotations"]:
        anns[a["image_id"]].append(a)
    return J["images"], anns, cats


def yolo_line(cls, p, w, h):
    q = (np.asarray(p, np.float64) / (w, h)).clip(0, 1).ravel()
    return f"{cls} " + " ".join(f"{v:.6f}" for v in q)


def write_coco(path, images, annotations, description):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"info": {"description": description}, "licenses": [], "categories": CATEGORIES,
                                "images": images, "annotations": annotations}))
