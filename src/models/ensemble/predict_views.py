#!/usr/bin/env python
"""Predictions of ONE member of the ensemble (env spatial; transformer members and Mask R-CNN; YOLO has its own script,
predict_views_yolo.py) on (a) a folder of photos, or (b) the validation photos seen from 8 views (test-time augmentation). GPU. The model code,
weights and input handling are those of the validated inference scripts (fm/infer_patches.py / genest.photo); nothing is trained.

  (a)  predict_views.py --member uni --mode dir --dirs <cond1>=<folder> <cond2>=<folder> ... --out <folder>    -> <out>/<cond>/<member>.json
  (b)  predict_views.py --member uni --mode tta --shard 0/4 --out <folder>                                      -> <out>/<member>_shard0of4.json  ({view: [detections]})

Photos are 0.5 um/px PNG files named <uid>.png. Detections are COCO results with image_id (as dataset/derived/v3/raw_0.5um/coco/val.json), full-frame
RLE in the photo's own frame; every detection with score >= 0.001 (--keep).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble")]
import views as V                                                             # noqa: E402

Image.MAX_IMAGE_PIXELS = None


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--member", required=True)
    ap.add_argument("--weights", default="averaged")
    ap.add_argument("--mode", choices=("dir", "tta"), required=True)
    ap.add_argument("--dirs", nargs="+", help="cond=folder pairs (mode dir)")
    ap.add_argument("--shard", default="0/1", help="i/n: the i-th of n parts of the validation photos (mode tta)")
    ap.add_argument("--views", type=int, nargs="+", default=list(V.VIEWS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", type=float, default=0.001)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    J = json.loads((ROOT / "dataset/derived/v3/raw_0.5um/coco/val.json").read_text())
    by_uid = {i["extra"]["uid"]: i for i in J["images"]}
    device = "cuda:0"
    out = Path(a.out)
    t0 = time.time()
    p = V.Predictor(a.member, a.weights, device, keep=a.keep)
    print(f"{a.member} {p.wname} loaded ({time.time() - t0:.0f} s)", flush=True)
    if a.mode == "dir":
        for pair in a.dirs:
            cond, folder = pair.split("=", 1)
            res, t1 = [], time.time()
            files = sorted(Path(folder).glob("*.png"))[: a.limit]
            for f in files:
                im = by_uid[f.stem]
                rgb = read_rgb(f)
                H, W = rgb.shape[:2]
                if (H, W) != (im["height"], im["width"]):
                    raise RuntimeError(f"{f}: {W} x {H} px, expected {im['width']} x {im['height']}")
                res += V.to_coco(p.predict(rgb), im["id"], H, W, "image_id")
            V.write_json(out / cond / f"{a.member}.json", res)
            print(f"  {cond}: {len(files)} photos, {len(res)} detections, {time.time() - t1:.0f} s", flush=True)
        return
    i, n = (int(x) for x in a.shard.split("/"))
    ims = sorted(J["images"], key=lambda x: x["id"])[i::n][: a.limit]
    root = ROOT / "dataset/derived/v3/raw_0.5um"
    res = {v: [] for v in a.views}
    t1 = time.time()
    for k, im in enumerate(ims):
        rgb = read_rgb(root / im["file_name"])
        H, W = rgb.shape[:2]
        if (H, W) != (im["height"], im["width"]):
            raise RuntimeError(f"{im['file_name']}: size differs from val.json")
        for v in a.views:
            rt = V.transform(rgb, v)
            dets = []
            for d in p.predict(rt):
                crop, x, y = V.back(np.asarray(d["mask"], bool), int(d["x1"]), int(d["y1"]), v, H, W)
                dets.append({"category_id": d["category_id"], "score": d["score"], "mask": crop, "x1": x, "y1": y})
            res[v] += V.to_coco(dets, im["id"], H, W, "image_id")
        if k % 10 == 0:
            print(f"  photo {k + 1}/{len(ims)}, {(time.time() - t1) / (k + 1):.1f} s per photo (8 views)", flush=True)
    V.write_json(out / f"{a.member}_shard{i}of{n}.json", {str(v): r for v, r in res.items()})
    print(f"done: {sum(len(r) for r in res.values())} detections, {time.time() - t1:.0f} s", flush=True)


if __name__ == "__main__":
    main()
