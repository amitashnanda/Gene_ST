#!/usr/bin/env python
"""P0 dataset: the ORIGINAL images at native resolution, for standard Ultralytics (rect) training.

No image is copied, resized or recoloured: images/{train,val}/<uid>.<ext> are symlinks to dataset_raw/<set>/Images/
(<ext> = the original extension, lower-cased). Labels are written from the original COCO polygons, normalized by the
original width/height. Same uids and train/val split as P1-P3 (tables/split.csv).
Safety: Ultralytics re-saves (in place) any JPEG that lacks the FFD9 end marker; through a symlink that would modify
an original. Such files are byte-copied instead of symlinked.
Usage (env spatial):  python src/preprocessing/training_data/build_yolo_native.py
Writes dataset/derived/native_yolo/{images,labels,coco,lists}/, data.yaml, README.md.
"""
import csv
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import coco, scale  # noqa: E402
from genest.config import Log, derived, load_config  # noqa: E402

CFG = load_config()


def jpeg_without_eoi(path):
    with open(path, "rb") as f:
        head = f.read(2)
        f.seek(-2, 2)
        return head == b"\xff\xd8" and f.read(2) != b"\xff\xd9"


def main():
    log = Log(CFG, "build_yolo_native")
    root = derived(CFG, "native_yolo")
    if root.exists():
        raise SystemExit(f"{root} exists; remove it first (never overwrite silently)")
    raw = Path(CFG["paths"]["raw"])
    man = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "manifest.csv"), newline=""))}
    split = {r["uid"]: r["split"] for r in csv.DictReader(open(derived(CFG, "tables", "split.csv"), newline=""))}

    coco_imgs, coco_anns, n_ann = defaultdict(list), defaultdict(list), defaultdict(int)
    plain, he2x = defaultdict(list), defaultdict(list)
    copied = []
    for folder, meta in CFG["sets"].items():
        images, anns, cats = coco.load_source(raw / folder / "_annotations.coco.json")
        for im in images:
            uid = f"{meta['code']}_{im['id']:04d}"
            m, s = man[uid], split[uid]
            src = raw / folder / "Images" / im["file_name"]
            dst = root / "images" / s / f"{uid}{os.path.splitext(im['file_name'])[1].lower()}"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if jpeg_without_eoi(src):
                shutil.copy2(src, dst)
                copied.append(uid)
            else:
                os.symlink(src, dst)
            w, h = im["width"], im["height"]
            img_id = len(coco_imgs[s]) + 1
            coco_imgs[s].append({"id": img_id, "file_name": f"images/{s}/{dst.name}", "width": w, "height": h,
                                 "extra": {"uid": uid, "set": folder, "original_file": im["file_name"],
                                           "domain": m["domain"], "stain": m["stain"], "tissue": m["tissue"],
                                           "group": m["group"], "native_um": float(m["native_um"])}})
            lines = []
            for a in anns[im["id"]]:
                cat = cats[a["category_id"]]
                p = scale.scale_polygon(a["segmentation"][0], 1.0, 1.0, w, h)      # float copy, clipped to the image
                n_ann[s] += 1
                coco_anns[s].append({"id": n_ann[s], "image_id": img_id, "category_id": coco.CAT_ID[cat],
                                     "segmentation": [p.ravel().round(3).tolist()],
                                     "area": round(scale.polygon_area(p), 3),
                                     "bbox": [round(v, 3) for v in scale.bbox_xywh(p)], "iscrowd": 0,
                                     "extra": {"src_ann_id": a["id"]}})
                lines.append(coco.yolo_line(coco.YOLO_CLASS[cat], p, w, h))
            lab = root / "labels" / s / f"{uid}.txt"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text("\n".join(lines) + "\n")
            plain[s].append(str(dst))
            he2x[s] += [str(dst)] * (2 if (s == "train" and m["stain"] == "HE") else 1)
        log(f"{folder}: {len(images)} images")

    for s in coco_imgs:
        coco.write_coco(root / "coco" / f"{s}.json", coco_imgs[s], coco_anns[s], f"GeneST native_yolo {s}")
    for d in ("he_ileum", "he_colon", "ihc"):
        ims = [i for i in coco_imgs["val"] if i["extra"]["domain"] == d]
        ids = {i["id"] for i in ims}
        coco.write_coco(root / "coco" / f"val_{d}.json", ims, [a for a in coco_anns["val"] if a["image_id"] in ids],
                        f"GeneST native_yolo val {d}")
    (root / "lists").mkdir(parents=True, exist_ok=True)
    for name, lst in (("train.txt", plain["train"]), ("train_he2x.txt", he2x["train"]), ("val.txt", plain["val"])):
        (root / "lists" / name).write_text("\n".join(lst) + "\n")
    (root / "data.yaml").write_text(f"# Ultralytics data file: original images (symlinks), native resolution\npath: {root}\n"
                                    "train: lists/train_he2x.txt   # H&E listed twice, as in P1-P3\nval: lists/val.txt\n"
                                    "names:\n  0: Crypt\n  1: Gland\n")
    n = {s: (len(coco_imgs[s]), sum(a["category_id"] == 1 for a in coco_anns[s]),
             sum(a["category_id"] == 2 for a in coco_anns[s])) for s in coco_imgs}
    (root / "README.md").write_text(
        "# native_yolo (P0)\n\nThe ORIGINAL images at native resolution, for standard Ultralytics rect training: "
        "`images/` holds symlinks to `dataset_raw` (nothing copied, resized or recoloured); labels are the original "
        "polygons normalized by the original width/height; same uids and split as P1-P3 (`../tables/split.csv`). "
        "Ultralytics resizes each image so its long side equals `imgsz` at load time.\n\n"
        + "\n".join(f"- {s}: {a} images, Crypt {b}, Gland {c}" for s, (a, b, c) in sorted(n.items())) + "\n"
        + (f"\nByte-copied instead of symlinked (JPEG without end marker): {copied}\n" if copied else ""))

    # checks: every link resolves to its original, counts match the dataset doc
    broken = [p for s in plain for p in plain[s] if not Path(p).exists()]
    tot = [sum(v[i] for v in n.values()) for i in range(3)]
    log(f"done: {dict(n)}; totals {tot}; broken links {len(broken)}; byte-copied {len(copied)}")
    assert tot == [len(man), sum(int(r["n_crypt"]) for r in man.values()), sum(int(r["n_gland"]) for r in man.values())] and not broken


if __name__ == "__main__":
    main()
