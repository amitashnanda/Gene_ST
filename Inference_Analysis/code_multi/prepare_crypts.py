#!/usr/bin/env python
"""Step 2: every model's predicted crypts in slide coordinates. CPU, env spatial.
As small_intestine_A1/code/prepare_crypts.py, with the sample's values; two changes that do not change A1's output:
- the finished results are listed for every patch set of the sample (visium_score.results lists only annotated sets, so a slide without annotation had none);
- a sample without the annotation gets no annotation result and no agreement fields.

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/spatial/bin/python code_multi/prepare_crypts.py [--only fm/uni2h_frozen_raw_rgb] [--workers 24]

Reads the finished Visium results (results/<category>/v3/<model>/<averaged|best|last>/<inference key>/: predictions.json, run_config.yaml, detections.csv) and the
annotation, writes <sample>/results/<category>/<model>/<weights>/<patch set>/crypts_slide.json. Nothing is predicted again.
- Crypts only, score at or above the result's own validated threshold (the same objects as its detections.csv; the ids are those of detections.csv).
- Outline: the outer borders of the predicted mask, taken from the patch's pixels to slide pixels (common.to_slide).
- Also stored per crypt: area, length (long side of the smallest rectangle around it), whether it touches the patch frame, whether the same crypt was also found in an
  overlapping patch of the set (merge_duplicates rule of the inference), and the overlap with the annotation (annotated samples only)."""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mu
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.validation import make_valid

from common import ANNOTATED, ANNOTATION, ROOT, SETS, SHORT, SLIDE_H, SLIDE_NAME, SLIDE_W, UM_PER_PX, patch_infos, result_dir, to_slide

sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
import visium_annotation_consistency as vc  # noqa: E402
import visium_inference as vi  # noqa: E402
import visium_score as v  # noqa: E402
from genest.photo.infer_patches import merge_duplicates  # noqa: E402

INFO = {s: patch_infos(s) for s in SETS}
ANN = {}


def results():
    """Finished results on the sample's patch sets: every run of the inference index and the ensembles (visium_score.results, for sets with or without annotation)."""
    out = []
    for j in vi.jobs():
        if j["s"] in SHORT and vi.inferred(j):
            out.append((j["r"]["root"], j["r"]["path"], j["r"]["title"], j["w"], j["s"], j["final"]))
    for e, t in v.ENSEMBLES:
        for w in vi.WEIGHTS:
            for s in SHORT:
                d = ROOT / "results/ensemble/v3" / e / w / s
                if (d / "predictions.json").is_file():
                    out.append(("ensemble", e, t, w, s, d))
    return out


def region(polys):
    """Outlines -> one valid shape (shapely)."""
    p = [Polygon(q) for q in polys if len(q) >= 3]
    return unary_union([x if x.is_valid else make_valid(x) for x in p]) if p else Polygon()


def annotated(short):
    """{patch file: [(outline in slide pixels, touches the frame)]} of the annotated crypts ({} without annotation); a patch that was annotated on its export
    keeps the name of the patch it was cut from."""
    if short not in ANN:
        out = {}
        if ANNOTATED:
            for name, _, objs in vc.load(SETS[short]["key"]):
                p = name if name in INFO[short] else next(k for k in INFO[short] if name.startswith(k.rsplit(".", 1)[0] + "_"))
                out[p] = [(np.asarray(xy, float) - 0.5, t, name) for k, _, t, xy in objs if k == 1]
        ANN[short] = out
    return ANN[short]


def outlines(seg):
    """RLE -> outer borders, pixel centres of the patch file."""
    m = mu.decode({"size": seg["size"], "counts": seg["counts"].encode() if isinstance(seg["counts"], str) else seg["counts"]})
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted((c for c in cs if len(c) >= 3), key=cv2.contourArea, reverse=True)
    return m, [c[:, 0, :].astype(float) for c in cs]


def length_um(polys, um):
    pts = np.vstack(polys).astype(np.float32) if polys else None
    return float(max(cv2.minAreaRect(pts)[1])) * um if pts is not None and len(pts) >= 3 else 0.0


def box_iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    i = max(0.0, w) * max(0.0, h)
    return i / max(1e-9, a[2] * a[3] + b[2] * b[3] - i)


def ids_of(rows, pred):
    """Predictions (class crypt, above threshold) -> the id number of their row in detections.csv (same patch, score, box)."""
    left = {}
    for r in rows:
        left.setdefault(r["patch"], []).append(r)
    out = []
    for p in sorted(pred, key=lambda p: -p["score"]):
        b = mu.toBbox({"size": p["segmentation"]["size"], "counts": p["segmentation"]["counts"].encode() if isinstance(p["segmentation"]["counts"], str) else p["segmentation"]["counts"]})
        cand = left.get(p["patch"], [])
        # same score (the table rounds it); the box only decides between equal scores: YOLO's table holds the detector's box, the others the mask's
        d = [(abs(float(r["score"]) - p["score"]) > 2e-4, -box_iou([float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h")], b)) for r in cand]
        i = min(range(len(d)), key=d.__getitem__) if d else -1
        if i < 0 or d[i][0] or -d[i][1] < 0.5:
            raise SystemExit(f"no row of detections.csv fits a prediction: {p['patch']} score {p['score']:.4f} box {b} best {cand[i] if i >= 0 else None}")
        out.append((p, cand.pop(i)))
    if any(left.values()):
        raise SystemExit(f"rows of detections.csv without a prediction: {sum(len(x) for x in left.values())}")
    return out


def finish(short, det):
    """Duplicates from overlapping patches, agreement with the annotation (annotated samples); det = {patch: [detection]}."""
    inst = [{"row": {"id": f"{p}|{d['detection_id']}", "patch": p, "class": "Crypt", "score": d["confidence"], "touches_patch_border": d["touches_patch_border"]}, "feat": None,
             "ring": max(d["segmentation_wsi"], key=lambda q: Polygon(q).area)} for p, L in det.items() for d in L]
    kept, _ = merge_duplicates(inst)
    of = {}
    for r in kept:
        for i in [x for x in r["duplicates_removed"].split(";") if x]:
            of[i] = r["id"]
    for p, L in det.items():
        gt = [(region([xy]), t) for xy, t, _ in annotated(short).get(p, [])]
        free = set(range(len(gt)))
        for d in sorted(L, key=lambda d: -d["confidence"]):
            k = of.get(f"{p}|{d['detection_id']}", "")
            d["duplicate_of"] = dict(patch_name=k.rsplit("|", 1)[0], detection_id=int(k.rsplit("|", 1)[1])) if k else None
            if not ANNOTATED:
                continue
            r = region(d["segmentation_wsi"])
            iou = [(r.intersection(g).area / max(1e-9, r.union(g).area), j) for j, (g, _) in enumerate(gt)]
            best = max(iou, default=(0.0, -1))
            take = max(((q, j) for q, j in iou if j in free), default=(0.0, -1))
            d["annotation"] = dict(best_iou=round(best[0], 4), right=bool(take[0] >= 0.5), annotated_crypt=int(take[1]) if take[0] >= 0.5 else None)
            if take[0] >= 0.5:
                free.discard(take[1])
    return det


def write(out, head, short, det, n_expected):
    patches = []
    for name, info in INFO[short].items():
        L = sorted(det.get(name, []), key=lambda d: d["detection_id"])
        patches.append(dict(patch_name=name, patch_image=str(SETS[short]["dir"] / name), patch_info=info, num_detections=len(L), detections=L))
    n = sum(p["num_detections"] for p in patches)
    assert n == n_expected, (out, n, n_expected)
    out.mkdir(parents=True, exist_ok=True)
    J = dict(wsi_info=dict(name=f"{Path(SLIDE_NAME).stem}_WSI", file=SLIDE_NAME, width=SLIDE_W, height=SLIDE_H, um_per_px=UM_PER_PX), **head, patch_set=short, num_patches=len(patches),
             total_detections=n, note="crypts only; detection = one predicted crypt; segmentation_wsi = list of outlines in slide pixels [x, y]; bbox_original_patch = slide pixels relative to the patch's corner",
             patches=patches)
    t = out / "crypts_slide.json.tmp"
    t.write_text(json.dumps(J, separators=(",", ":")))
    t.replace(out / "crypts_slide.json")
    return n


def one_result(job):
    cv2.setNumThreads(1)
    cat, model, title, w, key, d = job
    short = SHORT[key]
    cfg = yaml.safe_load((d / "run_config.yaml").read_text())
    thr = float(cfg["thresholds_best_f1"]["Crypt"])
    pred = [p for p in json.loads((d / "predictions.json").read_text()) if p["category_id"] == 1 and p["score"] >= thr]
    rows = [r for r in csv.DictReader(open(d / "detections.csv")) if r["class"] == "Crypt"]
    det, far = {}, 0.0
    for p, r in ids_of(rows, pred):
        info = INFO[short][p["patch"]]
        H, W = p["segmentation"]["size"]
        assert (W, H) == (info["output_width"], info["output_height"]), (d, p["patch"], W, H, info)
        m, cs = outlines(p["segmentation"])
        wsi = [[[round(x, 1), round(y, 1)] for x, y in to_slide(c, info)] for c in cs]
        a = np.vstack([np.array(q) for q in wsi])
        ys, xs = np.nonzero(m)
        c = to_slide([(xs.mean(), ys.mean())], info)[0]
        if r["slide_centroid_x"] not in ("", None):
            far = max(far, abs(c[0] - float(r["slide_centroid_x"])), abs(c[1] - float(r["slide_centroid_y"])))
        um = UM_PER_PX
        sx = info["original_width"] / W
        x0, y0, x1, y1 = a[:, 0].min() - info["wsi_xmin"], a[:, 1].min() - info["wsi_ymin"], a[:, 0].max() - info["wsi_xmin"], a[:, 1].max() - info["wsi_ymin"]
        det.setdefault(p["patch"], []).append(dict(
            detection_id=int(r["id"].rsplit("_", 1)[1]), **{"class": "crypt"}, confidence=round(float(p["score"]), 6),
            bbox_original_patch=dict(xmin=round(x0, 1), ymin=round(y0, 1), xmax=round(x1, 1), ymax=round(y1, 1), width=round(x1 - x0, 1), height=round(y1 - y0, 1)),
            centroid_wsi=[round(c[0], 1), round(c[1], 1)], area_um2=round(float(m.sum()) * (sx * um) ** 2, 1), length_um=round(length_um([np.array(q) for q in wsi], um), 1),
            touches_patch_border=int(xs.min() <= 1 or ys.min() <= 1 or xs.max() >= W - 2 or ys.max() >= H - 2), segmentation_wsi=wsi))
    finish(short, det)
    head = dict(category=cat, model=model, title=title, weights=w, threshold_crypt=thr, source=str((d / "predictions.json").relative_to(ROOT)), weights_file=str(cfg.get("weights", "")).split(ROOT.name + "/")[-1])
    n = write(result_dir(cat, model, w, short), head, short, det, len(rows))
    return f"{cat}/{model}/{w}/{short}", n, far


def annotation_result(short):
    """The annotated crypts in the same form (reference, weights 'reference')."""
    cat, model, title = ANNOTATION
    det = {}
    for p, L in annotated(short).items():
        info = INFO[short][p]
        for k, (xy, touch, name) in enumerate(L):
            wsi = [[[round(float(x), 1), round(float(y), 1)] for x, y in xy]]
            a = np.array(wsi[0])
            x0, y0, x1, y1 = a[:, 0].min() - info["wsi_xmin"], a[:, 1].min() - info["wsi_ymin"], a[:, 0].max() - info["wsi_xmin"], a[:, 1].max() - info["wsi_ymin"]
            g = region(wsi)
            det.setdefault(p, []).append(dict(
                detection_id=k, **{"class": "crypt"}, confidence=1.0, bbox_original_patch=dict(xmin=round(x0, 1), ymin=round(y0, 1), xmax=round(x1, 1), ymax=round(y1, 1), width=round(x1 - x0, 1), height=round(y1 - y0, 1)),
                centroid_wsi=[round(g.centroid.x, 1), round(g.centroid.y, 1)], area_um2=round(g.area * UM_PER_PX ** 2, 1), length_um=round(length_um([a], UM_PER_PX), 1), touches_patch_border=int(touch),
                annotated_on=name, segmentation_wsi=wsi))
    n = sum(len(L) for L in det.values())
    finish(short, det)
    head = dict(category=cat, model=model, title=title, weights="reference", threshold_crypt=None, source=str((v.ps.DATA / v.ps.SETS[SETS[short]["key"]]["annotation"] / "_annotations.coco.json").relative_to(ROOT)), weights_file="")
    return f"{cat}/{model}/reference/{short}", write(result_dir(cat, model, "reference", short), head, short, det, n), 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="only results whose category/model/weights contains this text")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    for s in SETS:
        annotated(s)
    jobs = [j for j in results() if a.only in f"{j[0]}/{j[1]}/{j[3]}"]
    with Pool(a.workers) as p:
        res = p.map(one_result, jobs, chunksize=1)
    if ANNOTATED and (not a.only or a.only in "/".join(ANNOTATION[:2])):
        res += [annotation_result(s) for s in SETS]
    print(len(res), "results;", sum(n for _, n, _ in res), "crypts; largest distance of a centroid from the stored slide_centroid (slide px):", round(max((f for _, _, f in res), default=0.0), 2))


if __name__ == "__main__":
    main()
