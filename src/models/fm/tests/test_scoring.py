#!/usr/bin/env python
"""The scoring path of src/models/fm, end to end, with the annotations as 'predictions'. CPU only.

  /path/to/envs/spatial/bin/python src/models/fm/tests/test_scoring.py [--limit N]

Every validation photo's outlines are rasterized on the decoder grid (1.0 µm/px, as the training targets), brought into
the form each head predicts, sent through InstanceModel.finish (the resampling into the 0.5 µm/px frame), written as
COCO results and scored with engine.score_dets (the project's evaluator). Forms:
  mask2former     coverage of every stride-4 cell (4 µm) as the logit map of the whole photo;
  maskrcnn 28     the object's tight box and its mask on 28 x 28 cells of that box (coverage, and coverage >= 0.5);
  maskrcnn 56     the same on 56 x 56 cells.
A correct path gives mask AP50 = 1.0 for every form. AP50:95 below 1.0 is what the head's mask format costs at the
strict overlap thresholds: the ceiling of a model with that head. Writes results/fm/v3/analysis/mask_path_ceiling.json."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import load_config, now, write_json  # noqa: E402
from data import WholeImages, instance_targets  # noqa: E402
from engine import brief, gt_file, score_dets  # noqa: E402
from genest import evaluation as ge  # noqa: E402
from model import InstanceModel  # noqa: E402

CFG = load_config()


def raw_mask2former(tg, h, w, up=8):
    """up: photo pixels per logit cell (8 = decoder grid at 1.0 µm/px, 4 = at 0.5 µm/px; tg on that grid)."""
    m = tg["masks"].numpy().astype(np.float32)
    n, hd, wd = m.shape
    hp, wp = hd + (-hd) % 32, wd + (-wd) % 32                           # the decoder image is padded to a multiple of 32
    pad = np.zeros((n, hp, wp), np.float32)
    pad[:, :hd, :wd] = m
    cov = pad.reshape(n, hp // 4, 4, wp // 4, 4).mean((2, 4))
    return {"size": (h, w), "scores": np.ones(n, np.float32), "labels": tg["labels"].numpy(), "logits": (cov - 0.5) * 8, "up": up}


def raw_maskrcnn(tg, h, w, size, binary):
    m = tg["masks"].numpy()
    boxes = tg["boxes"].numpy()
    probs = np.zeros((len(m), size, size), np.float32)
    for j, (x1, y1, x2, y2) in enumerate(boxes.astype(int)):
        c = cv2.resize(m[j, y1:y2, x1:x2].astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        probs[j] = (c >= 0.5) if binary else c
    return {"size": (h, w), "scores": np.ones(len(m), np.float32), "labels": tg["labels"].numpy(), "boxes": boxes, "probs": probs}


def results(raw, image_id):
    h, w = raw["size"]
    out = []
    for d in InstanceModel.finish(raw):
        mh, mw = d["mask"].shape
        out.append({"image_id": int(image_id), "category_id": d["label"] + 1, "segmentation": ge.rle_from_crop(d["mask"], d["x1"], d["y1"], h, w),
                    "bbox": [float(d["x1"]), float(d["y1"]), float(mw), float(mh)], "score": 1.0})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    ds = WholeImages(CFG, "val", limit=a.limit)
    gt = ge.load_gt(gt_file(CFG, "val"))
    forms = {"mask2former (4 µm logit cells)": lambda t, h, w: raw_mask2former(t, h, w),
             "maskrcnn 28 x 28, coverage": lambda t, h, w: raw_maskrcnn(t, h, w, 28, False),
             "maskrcnn 28 x 28, binary": lambda t, h, w: raw_maskrcnn(t, h, w, 28, True),
             "maskrcnn 56 x 56, coverage": lambda t, h, w: raw_maskrcnn(t, h, w, 56, False),
             "maskrcnn 56 x 56, binary": lambda t, h, w: raw_maskrcnn(t, h, w, 56, True)}
    fine = "mask2former, decoder grid at 0.5 µm/px (2 µm logit cells)"     # targets on the photo's own grid (um_dec 0.5)
    dets = {k: [] for k in list(forms) + [fine]}
    n_obj = 0
    for i in range(len(ds)):
        im, polys = ds.items[i]                                          # outlines only: the image itself is not needed
        h, w = im["height"], im["width"]
        tg = instance_targets(polys, h, w)
        n_obj += len(tg["labels"])
        if len(tg["labels"]):
            for k, f in forms.items():
                dets[k] += results(f(tg, h, w), im["id"])
            dets[fine] += results(raw_mask2former(instance_targets(polys, h, w, 1.0), h, w, up=4), im["id"])
    ids = [ds.meta(i)["id"] for i in range(len(ds))]
    out, ok = {}, True
    for k in dets:
        m = score_dets(gt, dets[k], ids, nb=1)
        b = brief(m)
        a50 = {f"{d} {c}": v["mask"]["AP50"] for d, dom in m["domains"].items() for c, v in dom["classes"].items()}
        a75 = {f"{d} {c}": v["mask"]["AP75"] for d, dom in m["domains"].items() for c, v in dom["classes"].items()}
        out[k] = {"results": len(dets[k]), "primary_HE_crypt_AP": b["primary"], "mask_AP_all": b["mask_all"], "box_AP_all": b["box_all"],
                  "crypt_AP": {d: b.get(f"crypt_{d}") for d in ("he_ileum", "he_colon", "ihc")},
                  "gland_AP": {d: b.get(f"gland_{d}") for d in ("he_ileum", "he_colon", "ihc")}, "lowest_AP50": min(a50.values()), "lowest_AP75": min(a75.values())}
        ok &= min(a50.values()) > 0.995
        print(f"{k:32s} results {len(dets[k]):5d}/{n_obj}: primary (H&E crypt AP50:95) {b['primary']:.4f}; crypt ileum / colon / IHC "
              f"{b['crypt_he_ileum']:.3f} / {b['crypt_he_colon']:.3f} / {b['crypt_ihc']:.3f}; gland {b['gland_he_ileum']:.3f} / {b['gland_he_colon']:.3f} / "
              f"{b['gland_ihc']:.3f}; lowest AP50 {min(a50.values()):.4f}, lowest AP75 {min(a75.values()):.4f}", flush=True)
    if not a.limit:
        f = Path(CFG["paths"]["results"]) / "analysis" / "mask_path_ceiling.json"
        write_json(f, {"what": "annotations in the form each head predicts, sent through InstanceModel.finish and scored (245 validation photos)",
                       "date": now(), "photos": len(ds), "objects": n_obj, "forms": out})
        print(f"written: {f}")
    print("PASS" if ok else "FAIL: mask AP50 below 1.0, the mask path loses or misplaces objects")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
