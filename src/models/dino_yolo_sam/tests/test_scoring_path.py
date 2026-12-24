"""Scoring path of version 3: annotations sent through the prediction path must score (almost) perfectly.

  python src/models/dino_yolo_sam/tests/test_scoring_path.py [--limit N] [--out FILE.json]
                                             (env spatial or bench_yolo26; CPU, about a minute; needs the built v3 data)

For every validation photo of the protocol (v3: 245), the polygons of its CANVAS label file are drawn as masks on the
1024 x 1024 canvas, which is the form in which the model predicts. They go through evaluate.to_frame (canvas -> frame of
the ground truth) and are scored against dataset/derived/v3/raw_0.5um/coco/val.json with genest.evaluation.score,
exactly as predictions are.
* Mask AP50 must be 1.0 (>= 0.99 required): a wrong frame, scale, offset or image id would lose it.
* Mask AP50:95 of this test is the CEILING that the canvas resolution sets for the pipeline: a photo is shown to the
  model at 1024 px on its long side, and outlines cannot come back finer than that. It is printed per class and domain.
No model, no GPU. `--help` only prints this text.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
import canvas as C  # noqa: E402
from common import derived, label_path, load_config, read_csv, val_all  # noqa: E402
from evaluate import SIZE, plan_of, to_frame, val_items  # noqa: E402
from genest.evaluation import load_gt, score  # noqa: E402

CFG = load_config()


def canvas_masks(uid, role):
    """The canvas label file as detections in the model's output form: [{'mask' bool crop, 'x1', 'y1', 'score', 'cls'}]."""
    out = []
    for c, xy in C.read_yolo_polygons(label_path(CFG, uid, role)):
        px = np.round(xy * SIZE).astype(np.int32)
        x1, y1 = np.maximum(px.min(0), 0)
        x2, y2 = np.minimum(px.max(0) + 1, SIZE)
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        m = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.fillPoly(m, [px - [x1, y1]], 1)
        if m.any():
            out.append({"mask": m.astype(bool), "x1": int(x1), "y1": int(y1), "score": 1.0, "cls": int(c)})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="only N validation photos (quick look; the AP50 requirement still holds)")
    ap.add_argument("--out", help="also write the numbers to this JSON file")
    a = ap.parse_args()
    gt = load_gt(CFG["paths"]["val_coco"])
    uid2id = {im["extra"]["uid"]: im["id"] for im in gt.dataset["images"]}
    build = {b["uid"]: b for b in read_csv(derived(CFG, "tables", "build.csv"))}
    items = val_items(val_all(CFG), a.limit)
    if not a.limit:
        assert len(items) == int(CFG["protocol"]["val_images"]) == len(uid2id), (len(items), len(uid2id))
    dets, n_obj, n_gt = [], 0, 0
    for uid, role, _ in items:
        im = gt.imgs[uid2id[uid]]
        cd = canvas_masks(uid, role)
        res = to_frame(cd, plan_of(build[uid]), im["width"], im["height"])
        for x in res:
            x["image_id"] = uid2id[uid]
        dets += res
        n_obj += len(cd)
        n_gt += len(gt.getAnnIds(imgIds=uid2id[uid]))
    ids = [uid2id[u] for u, _, _ in items]
    m = score(gt, dets, img_ids=ids, nb=1)
    rows, worst50 = {}, 1.0
    for d, r in m["domains"].items():
        for c, v in r["classes"].items():
            rows[f"{d} {c}"] = {k: v["mask"].get(k) for k in ("AP", "AP50", "AP75")}
            if v["mask"].get("AP50") is not None and np.isfinite(v["mask"]["AP50"]):
                worst50 = min(worst50, v["mask"]["AP50"])
    for k, v in rows.items():
        print(f"  {k:20s} mask AP50:95 {v['AP']:.3f}   AP50 {v['AP50']:.3f}   AP75 {v['AP75']:.3f}")
    prim = m.get("primary", {}).get("value")
    print(f"{len(items)} validation photos ({val_all(CFG)}): {n_gt} annotated objects, {n_obj} canvas polygons, {len(dets)} came back; "
          f"primary (H&E crypt AP50:95) ceiling {prim:.3f}; lowest mask AP50 over classes and domains {worst50:.3f}")
    if a.out:
        Path(a.out).write_text(json.dumps({"photos": len(items), "annotated": n_gt, "returned": len(dets), "primary_ceiling": prim,
                                           "lowest_AP50": worst50, "per_domain_class": rows}, indent=1))
    ok = n_obj == n_gt == len(dets) and worst50 >= 0.99
    print("PASS" if ok else "FAIL: objects were lost or displaced on the way from the canvas to the ground-truth frame")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
