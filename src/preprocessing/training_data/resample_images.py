#!/usr/bin/env python
"""Step 2b: resample every training image ONCE, from the original file, to 0.5 µm/px (raw RGB) + exact labels.

Same factor in x and y; INTER_AREA to shrink, the configured method (Lanczos) to enlarge, native pixels kept within 3 %.
Never a fixed width x height, never a crop. Polygons scaled by the exact per-axis factors; bbox and area recomputed.

Usage (env spatial):  python src/preprocessing/training_data/resample_images.py [--limit N] [--out NAME]
  --limit N   N images per folder only (smoke test), written to dataset/derived/<NAME or smoke_raw>
Writes <variant>/images/{train,val}/<uid>.png, labels/{train,val}/<uid>.txt (YOLO-seg), coco/{train,val,val_<domain>}.json,
lists/{train,train_he2x,val}.txt, data.yaml, README.md and tables/scale_table.csv.
"""
import argparse
import csv
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import coco, scale  # noqa: E402
from genest.config import Log, derived, load_config  # noqa: E402
from genest.io import load_rgb, save_png  # noqa: E402

CFG = load_config()
SC = CFG["scale"]


def work(task):
    t0 = time.time()
    img = load_rgb(task["src"])
    h, w = img.shape[:2]
    assert (w, h) == (task["width"], task["height"]), f"{task['uid']}: size {w}x{h} != COCO {task['width']}x{task['height']}"
    w2, h2, sx, sy, method = scale.plan_resize(w, h, task["native_um"], SC["target_um_per_px"], SC["keep_tolerance"])
    out = scale.resample(img, w2, h2, method, SC["enlarge_interpolation"])
    save_png(task["dst"], out)
    polys = []
    for cat, flat, aid in task["anns"]:
        p = scale.scale_polygon(flat, sx, sy, w2, h2)
        polys.append((cat, p.round(3).tolist(), aid))
    return dict(uid=task["uid"], w2=w2, h2=h2, sx=sx, sy=sy, method=method, polys=polys, sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    name = args.out or (CFG["variants"]["raw"] if not args.limit else "smoke_raw")
    root = derived(CFG, name)
    log = Log(CFG, "resample_images" + ("_smoke" if args.limit else ""))
    if root.exists():
        raise SystemExit(f"{root} exists; remove it first (never overwrite silently)")
    raw = Path(CFG["paths"]["raw"])
    man = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "manifest.csv"), newline=""))}
    split = {r["uid"]: r["split"] for r in csv.DictReader(open(derived(CFG, "tables", "split.csv"), newline=""))}

    tasks, per_set = [], defaultdict(int)
    for folder in CFG["sets"]:
        images, anns, cats = coco.load_source(raw / folder / "_annotations.coco.json")
        code = CFG["sets"][folder]["code"]
        for im in images:
            uid = f"{code}_{im['id']:04d}"
            if args.limit and per_set[folder] >= args.limit:
                continue
            per_set[folder] += 1
            m = man[uid]
            tasks.append(dict(uid=uid, src=str(raw / folder / "Images" / im["file_name"]),
                              dst=str(root / "images" / split[uid] / f"{uid}.png"), width=im["width"],
                              height=im["height"], native_um=float(m["native_um"]),
                              size=int(m["bytes"]),
                              anns=[(cats[a["category_id"]], a["segmentation"][0], a["id"]) for a in anns[im["id"]]]))
    tasks.sort(key=lambda t: -t["size"])                      # big files first: better load balance
    log(f"{len(tasks)} images -> {root}  (workers {CFG['workers']}, enlarge: {SC['enlarge_interpolation']})")

    results, t0 = {}, time.time()
    with Pool(CFG["workers"]) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks, chunksize=1), 1):
            results[r["uid"]] = r
            if i % 100 == 0 or i == len(tasks):
                log(f"  {i}/{len(tasks)} done, {time.time() - t0:.0f} s")

    # Labels, COCO, lists, tables.
    coco_imgs, coco_anns, n_ann = defaultdict(list), defaultdict(list), defaultdict(int)
    he2x, plain = defaultdict(list), defaultdict(list)
    scale_rows = []
    for t in sorted(tasks, key=lambda t: t["uid"]):
        uid, r, m = t["uid"], results[t["uid"]], man[t["uid"]]
        s = split[uid]
        img_id = len(coco_imgs[s]) + 1
        coco_imgs[s].append({"id": img_id, "file_name": f"images/{s}/{uid}.png", "width": r["w2"], "height": r["h2"],
                             "extra": {"uid": uid, "set": m["set"], "original_file": m["file_name"],
                                       "orig_width": t["width"], "orig_height": t["height"], "domain": m["domain"],
                                       "stain": m["stain"], "tissue": m["tissue"], "group": m["group"],
                                       "native_um": float(m["native_um"]), "sx": r["sx"], "sy": r["sy"]}})
        lines = []
        for cat, pts, aid in r["polys"]:
            p = np.asarray(pts)
            n_ann[s] += 1
            coco_anns[s].append({"id": n_ann[s], "image_id": img_id, "category_id": coco.CAT_ID[cat],
                                 "segmentation": [p.ravel().round(3).tolist()], "area": round(scale.polygon_area(p), 3),
                                 "bbox": [round(v, 3) for v in scale.bbox_xywh(p)], "iscrowd": 0,
                                 "extra": {"src_ann_id": aid}})
            lines.append(coco.yolo_line(coco.YOLO_CLASS[cat], p, r["w2"], r["h2"]))
        lab = root / "labels" / s / f"{uid}.txt"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text("\n".join(lines) + "\n")
        path = str(root / "images" / s / f"{uid}.png")
        plain[s].append(path)
        he2x[s] += [path] * (2 if (s == "train" and m["stain"] == "HE") else 1)
        scale_rows.append(dict(uid=uid, set=m["set"], split=s, native_um=m["native_um"], native_how=m["native_how"],
                               factor=round(float(m["native_um"]) / SC["target_um_per_px"], 4), method=r["method"],
                               interp={"area": "INTER_AREA", "enlarge": SC["enlarge_interpolation"], "keep": "none"}[r["method"]],
                               w=t["width"], h=t["height"], w2=r["w2"], h2=r["h2"], sx=round(r["sx"], 6), sy=round(r["sy"], 6)))
    for s in coco_imgs:
        coco.write_coco(root / "coco" / f"{s}.json", coco_imgs[s], coco_anns[s], f"GeneST {name} {s}")
    for d in ("he_ileum", "he_colon", "ihc"):
        ims = [i for i in coco_imgs.get("val", []) if i["extra"]["domain"] == d]
        ids = {i["id"] for i in ims}
        coco.write_coco(root / "coco" / f"val_{d}.json", ims, [a for a in coco_anns.get("val", []) if a["image_id"] in ids],
                        f"GeneST {name} val {d}")
    (root / "lists").mkdir(parents=True, exist_ok=True)
    (root / "lists" / "train.txt").write_text("\n".join(plain["train"]) + "\n")
    (root / "lists" / "train_he2x.txt").write_text("\n".join(he2x["train"]) + "\n")
    (root / "lists" / "val.txt").write_text("\n".join(plain["val"]) + "\n")
    (root / "data.yaml").write_text(f"# Ultralytics data file (labels: <path>/labels/... next to images/...)\npath: {root}\n"
                                    "train: lists/train_he2x.txt   # H&E listed twice\nval: lists/val.txt\n"
                                    "names:\n  0: Crypt\n  1: Gland\n")
    if not args.limit:
        with open(derived(CFG, "tables", "scale_table.csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, list(scale_rows[0]))
            wr.writeheader()
            wr.writerows(scale_rows)
    n = {s: (len(coco_imgs[s]), sum(a["category_id"] == 1 for a in coco_anns[s]),
             sum(a["category_id"] == 2 for a in coco_anns[s])) for s in coco_imgs}
    (root / "README.md").write_text(
        f"# {name}\n\nRaw RGB (no colour step), resampled once from the originals to {SC['target_um_per_px']} µm/px "
        f"(INTER_AREA to shrink, {SC['enlarge_interpolation']} to enlarge, native kept within {SC['keep_tolerance']:.0%}).\n"
        f"Used by P1 (basic augmentation) and P4 (basic + stain augmentation). Split: ../tables/split.csv.\n\n"
        + "\n".join(f"- {s}: {a} images, Crypt {b}, Gland {c}" for s, (a, b, c) in sorted(n.items())) + "\n")
    log(f"done in {time.time() - t0:.0f} s: " + ", ".join(f"{s} {v}" for s, v in sorted(n.items())))
    if args.limit:
        log(f"smoke output in {root}; remove with: rm -r {root}")


if __name__ == "__main__":
    main()
