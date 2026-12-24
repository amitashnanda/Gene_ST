#!/usr/bin/env python
"""Filled overlays of a patch-inference result (any model family): the regions of the detected crypts and glands are filled
in colour over the ORIGINAL patch (also for models that saw colour-normalized copies), not only outlined.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/benchmark/visium/visium_filled_overlays.py <result folder> [--raw dataset/inference_dataset/<patch folder>] [--workers 8] [--title "..."]

Works on every result folder of yolo/infer.py, dino_yolo_sam/infer_patches.py, genest/photo/infer_patches.py and
fm/infer_patches.py, because they all write predictions.json (COCO-style results per patch: RLE masks in patch pixels,
class 1 = Crypt, 2 = Gland, score) and run_config.yaml (with the applied score thresholds, `thresholds_best_f1`).
Only instances at or above those thresholds are drawn: the same instances as in detections.csv (per patch; duplicates from
overlapping patches are not removed in the pictures).

Writes into the result folder: overlays_filled/<patch>.jpg (crypt yellow, gland cyan, 45 % fill, solid outline, a header with
the counts) and overview_filled.jpg (all patches as small pictures). Nothing else is changed. CPU only.
--normalized: the same regions over the image THE MODEL SAW, for the models that read colour-normalized copies:
overlays_filled_normalized/ and overview_filled_normalized.jpg. Models that read the raw patches have no such folder.
(DINO arms: the normalized canvas without its border.) For these models the header says which of the two pictures it is.

The patch pictures come from --raw; without it from the folder named in run_config.yaml `input`, mapped back from the
colour-normalized copies (dataset/derived/v3/inference/reinhard_<x>/...) to dataset/inference_dataset/.
"""
import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mask_utils

ROOT = Path(__file__).resolve().parents[3]
CLASS = {1: "Crypt", 2: "Gland"}
FILL = {1: (0, 230, 255), 2: (255, 255, 0)}         # BGR: crypt yellow, gland cyan (the colours of yolo/infer.py)
EDGE = {1: (0, 150, 210), 2: (180, 150, 0)}
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
MAX_SIDE = 2000
ALPHA = 0.45


def raw_folder(run_config, raw=None):
    """Folder of the ORIGINAL patches of a result."""
    if raw:
        return Path(raw).resolve()
    inp = Path(run_config["input"]).resolve()
    base = (ROOT / "dataset" / "derived" / "v3" / "inference").resolve()
    if base in inp.parents:                                   # dataset/derived/v3/inference/<reinhard_x>/<tissue>/...
        rel = inp.relative_to(base).parts[1:]
        return (ROOT / "dataset" / "inference_dataset" / Path(*rel)).resolve()
    return inp


def model_input(rc):
    """(folder of the colour-normalized pictures the model saw, crops or None) of a result; (None, None) if it saw the raw patches.
    crops: DINO arms only, patch stem -> (left, top, width, height) of the patch on its canvas."""
    if rc.get("prepared"):                                   # DINO arms: canvases
        prep = Path(rc["prepared"])
        rows = list(csv.DictReader(open(prep / "canvas.csv")))
        return prep / "images", {Path(r["patch"]).stem: tuple(int(r[k]) for k in ("left", "top", "new_w", "new_h")) for r in rows}
    used = Path(rc.get("pixels_from") or rc["input"])
    base = (ROOT / "dataset" / "derived" / "v3" / "inference").resolve()
    return (used, None) if base in used.resolve().parents else (None, None)


def draw_one(job):
    """One patch: fill + outline of its instances over the picture; -> (file name, number of crypts, number of glands)."""
    patch_path, preds, thr, title, out_path, out_path_small, crop = job
    cv2.setNumThreads(1)
    img = cv2.imread(str(patch_path), cv2.IMREAD_COLOR)
    if img is None:
        return Path(patch_path).name, -1, -1
    if crop is not None:
        img = img[crop[1]:crop[1] + crop[3], crop[0]:crop[0] + crop[2]]
    h, w = img.shape[:2]
    sc = min(1.0, MAX_SIDE / max(h, w))
    oh, ow = max(1, round(h * sc)), max(1, round(w * sc))
    ov = cv2.resize(img, (ow, oh), interpolation=cv2.INTER_AREA).astype(np.float32)
    n = {1: 0, 2: 0}
    edges = []
    for cat in (2, 1):                                        # glands first, crypts on top
        for d in sorted((p for p in preds if p["category_id"] == cat), key=lambda p: p["score"]):
            if d["score"] < thr[CLASS[cat]]:
                continue
            seg = d["segmentation"]
            counts = seg["counts"].encode() if isinstance(seg["counts"], str) else seg["counts"]
            m = mask_utils.decode({"size": seg["size"], "counts": counts})
            if m.shape != (h, w):                              # (a model worked on a copy of another size: should not happen)
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            ms = cv2.resize(m, (ow, oh), interpolation=cv2.INTER_NEAREST)
            sel = ms > 0
            ov[sel] = (1 - ALPHA) * ov[sel] + ALPHA * np.array(FILL[cat], np.float32)
            cs, _ = cv2.findContours(ms, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            edges.append((cat, cs))
            n[cat] += 1
    ov = ov.clip(0, 255).astype(np.uint8)
    lw = 2 if max(ow, oh) < 1200 else 3
    for cat, cs in edges:
        cv2.drawContours(ov, cs, -1, EDGE[cat], lw, cv2.LINE_AA)
    label = f"{title} | {Path(patch_path).name[:44]} | {n[1]} crypts, {n[2]} glands (score >= {thr['Crypt']:.2f} / {thr['Gland']:.2f})"
    fs = 0.55
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    while tw > ow - 14 and fs > 0.30:
        fs -= 0.03
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    bar = th + 16
    cv2.rectangle(ov, (0, 0), (ow, bar), (0, 0, 0), -1)
    cv2.putText(ov, label, (7, th + 8), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    for k, (cat, tag) in enumerate(((1, "crypt"), (2, "gland"))):
        x = ow - 190 + k * 95
        if x > tw + 30:
            cv2.rectangle(ov, (x, 5), (x + 16, 5 + th + 5), FILL[cat], -1)
            cv2.putText(ov, tag, (x + 21, th + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    small = cv2.resize(ov, (480, max(1, round(480 * oh / ow))), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path_small), small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Path(patch_path).name, n[1], n[2]


def montage(smalls, out, cols=4):
    """Contact sheet of the small overlays."""
    ims = [cv2.imread(str(p)) for p in smalls]
    ims = [i for i in ims if i is not None]
    if not ims:
        return
    ch = max(i.shape[0] for i in ims)
    ims = [cv2.copyMakeBorder(i, 0, ch - i.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for i in ims]
    while len(ims) % cols:
        ims.append(np.full_like(ims[0], 255))
    rows = [np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]
    sheet = np.vstack(rows)
    f = min(1.0, 6000 / max(sheet.shape[:2]))
    if f < 1:
        sheet = cv2.resize(sheet, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def make(res, raw=None, workers=8, title=None, normalized=False):
    """Filled overlays of the result folder `res` over the original patches, or (normalized=True) over the colour-normalized pictures
    the model saw; -> dict(patch name -> (crypts, glands)) at the applied thresholds (empty if there are no such pictures)."""
    res = Path(res)
    rc = yaml.safe_load((res / "run_config.yaml").read_text())
    pix, crops = model_input(rc)
    if normalized and pix is None:
        return {}
    thr = {"Crypt": float(rc["thresholds_best_f1"]["Crypt"]), "Gland": float(rc["thresholds_best_f1"]["Gland"])}
    raw = raw_folder(rc, raw)
    preds = json.loads((res / "predictions.json").read_text())
    by = {}
    for p in preds:
        by.setdefault(p["patch"], []).append(p)
    suffix = "_normalized" if normalized else ""
    out = res / f"overlays_filled{suffix}"
    out.mkdir(exist_ok=True)
    small = out / "_small"
    small.mkdir(exist_ok=True)
    title = title or f"{rc.get('exp') or rc.get('model') or ''}"
    if pix is not None:                                       # two kinds of pictures exist: say which one this is
        title += " | NORMALIZED image (model input)" if normalized else " | ORIGINAL patch"
    files = sorted(p for p in raw.iterdir() if p.suffix.lower() in IMG_EXT)
    jobs = []
    for f in files:
        jobs.append((pix / f"{f.stem}.png" if normalized else f, by.get(f.name, []), thr, title, out / f"{f.stem}.jpg", small / f"{f.stem}.jpg", crops[f.stem] if normalized and crops else None))
    with Pool(min(workers, max(1, len(jobs)))) as pool:
        res_ = pool.map(draw_one, jobs)
    montage([small / f"{f.stem}.jpg" for f in files], res / f"overview_filled{suffix}.jpg")
    for p in small.iterdir():
        p.unlink()
    small.rmdir()
    missing = [n for n, a, _ in res_ if a < 0]
    if missing:
        print(f"WARNING {len(missing)} patches without a picture: {missing[:3]}")
    return {n: (a, b) for n, a, b in res_}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("result", help="result folder with predictions.json and run_config.yaml")
    ap.add_argument("--raw", help="folder of the original patches")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--title")
    ap.add_argument("--normalized", action="store_true", help="over the colour-normalized pictures the model saw (overlays_filled_normalized/)")
    a = ap.parse_args()
    r = make(a.result, a.raw, a.workers, a.title, a.normalized)
    print(f"{a.result}: {len(r)} patches; crypts {sum(v[0] for v in r.values())}, glands {sum(v[1] for v in r.values())} drawn")
