#!/usr/bin/env python
"""Scores of every stored Visium result against the annotation (test data, not verified by a pathologist). CPU.

  cd Gene_ST;  <env spatial python> src/benchmark/visium/visium_score.py --out results/benchmark/v3/visium_20261125/scores [--nb 1000] [--workers 64]

Ground truth: <annotation>/_annotations.coco.json of each patch set (patch_sets.yaml). Predictions: results/<category>/v3/<model>/<weights>/<patch set>/
predictions.json (everything with score >= 0.05). Same evaluator as the validation photos (genest.evaluation: COCO matching, up to 300 per image),
in the pixels of the annotated image. One annotated image of the small-intestine old patches is a 0.5 µm/px crop of patch_0007: the predictions made on
the whole patch are cut and scaled to it.

Per result and class: mask AP50:95, AP50; precision, recall, F1 at overlap 0.5 with the result's own (validated) thresholds; the best F1 any threshold
gives (optimistic: chosen on these images); mean overlap of the matched objects; found at all = share of the annotated objects covered by a detection
above threshold of either class at overlap 0.5; different objects found = the copies of one object in overlapping patches count once, and it is
found if the model finds it (same class, overlap 0.5) in at least one patch.
READ WITH CARE: the annotation may miss objects, so false positives are partly unannotated objects: precision and AP are lower
bounds, recall is safer. The patches of one set overlap, the three small-intestine sets show the same tissue, and everything comes from three slides.

Groups: SI = mean of the three small-intestine sets, LI = mean of the two large-intestine sets, ALL = mean of SI and LI.
--nb: paired bootstrap over patches (same draws for every model) of the differences to a reference, averaged weights.
Writes scores.csv (one row per result and class), summary.md, bootstrap.csv.
"""
import argparse
import contextlib
import csv
import io
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import yaml
from pycocotools import mask as mu
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
import patch_sets as ps  # noqa: E402
import visium_annotation_consistency as vc  # noqa: E402
import visium_inference as vi  # noqa: E402
from genest import evaluation as ge  # noqa: E402

CLS = {1: "Crypt", 2: "Gland"}
SETS = [s for s, v in ps.SETS.items() if v["annotation"]]
SI, LI = [s for s in SETS if s.startswith("small")], [s for s in SETS if s.startswith("large")]
ENSEMBLES = (("six_plain", "Ensemble of six, plain average"), ("four_transformers_plain", "Ensemble of four transformers, plain"), ("six_calibrated", "Ensemble of six, calibrated"))
THRS = np.round(np.arange(0.05, 0.976, 0.025), 3)
GT = {}


def annotation(s):
    """-> (COCO object, {file name: image id}, name map rows by annotated file name)."""
    if s not in GT:
        d = ps.DATA / ps.SETS[s]["annotation"]
        J = json.loads((d / "_annotations.coco.json").read_text())
        for im in J["images"]:
            im["extra"] = {"domain": ps.SETS[s]["tissue"]}
        for a in J["annotations"]:
            im = next(i for i in J["images"] if i["id"] == a["image_id"])
            r = mu.merge(mu.frPyObjects([list(map(float, p)) for p in a["segmentation"]], im["height"], im["width"]))
            a["segmentation"] = {"size": r["size"], "counts": r["counts"].decode()}
            a["bbox"] = [float(x) for x in mu.toBbox(r)]
            a["area"] = float(mu.area(r))
            a["iscrowd"] = 0
        with contextlib.redirect_stdout(io.StringIO()):
            c = COCO()
            c.dataset = J
            c.createIndex()
        rows = {r["patch_name"]: r for r in csv.DictReader(open(d / "metadata" / "name_map.csv"))}
        GT[s] = (c, {i["file_name"]: i["id"] for i in J["images"]}, rows)
    return GT[s]


def different(s):
    """{annotation id: number of the different object it is a copy of} (rule of merge_duplicates, as in visium_annotation_consistency)."""
    coco, ids, _ = annotation(s)
    inst = []
    for f, _, objs in vc.load(s):
        anns = coco.loadAnns(coco.getAnnIds(imgIds=[ids[f]]))
        assert len(anns) == len(objs)
        for a, (k, _, touch, xy) in zip(anns, objs):
            assert a["category_id"] == k
            inst.append({"row": {"id": str(a["id"]), "patch": f, "class": CLS[k], "score": 1.0, "touches_patch_border": int(touch)}, "feat": None, "ring": [list(x) for x in xy]})
    u, _ = vc.merge_duplicates(inst)
    out = {}
    for n, r in enumerate(u):
        for i in [r["id"], *[x for x in r["duplicates_removed"].split(";") if x]]:
            out[int(i)] = (n, r["class"])
    return out


def crop_of(s):
    """Annotated images that are a scaled crop of the patch the models saw: {patch file: (annotated file, x, y, w, h)}."""
    out = {}
    if s == "small_intestine_old_patches_A1":
        for f in annotation(s)[1]:
            if f.startswith("patch_0007_x"):
                p = dict((t[0], int(t[1:])) for t in f.split("_0.50um")[0].split("_")[2:])
                out["patch_0007.png"] = (f, p["x"], p["y"], p["w"], p["h"])
    return out


def detections(d, s):
    """predictions.json of a result -> COCO results in the annotated images' frames."""
    coco, ids, _ = annotation(s)
    crops, out = crop_of(s), []
    for p in json.loads((d / "predictions.json").read_text()):
        f, seg = p["patch"], p["segmentation"]
        if f in crops:
            f, x, y, w, h = crops[f]
            m = mu.decode({"size": seg["size"], "counts": seg["counts"].encode() if isinstance(seg["counts"], str) else seg["counts"]})[y:y + h, x:x + w]
            im = coco.imgs[ids[f]]
            m = cv2.resize(m * 255, (im["width"], im["height"]), interpolation=cv2.INTER_AREA) > 127
            if not m.any():
                continue
            r = mu.encode(np.asfortranarray(m.astype(np.uint8)))
            seg = {"size": r["size"], "counts": r["counts"].decode()}
        else:
            seg = {"size": seg["size"], "counts": seg["counts"] if isinstance(seg["counts"], str) else seg["counts"].decode()}
        out.append({"image_id": ids[f], "category_id": p["category_id"], "score": float(p["score"]), "segmentation": seg, "bbox": [float(v) for v in mu.toBbox({"size": seg["size"], "counts": seg["counts"].encode()})]})
    return out


def results():
    out = []
    for j in vi.jobs():
        if j["s"] in SETS and vi.inferred(j):
            out.append((j["r"]["root"], j["r"]["path"], j["r"]["title"], j["w"], j["s"], j["final"]))
    for e, t in ENSEMBLES:
        for w in vi.WEIGHTS:
            for s in SETS:
                d = ROOT / "results/ensemble/v3" / e / w / s
                if (d / "predictions.json").is_file():
                    out.append(("ensemble", e, t, w, s, d))
    return out


def one(job):
    cv2.setNumThreads(1)
    cat_, model, title, w, s, d = job
    coco, ids, _ = annotation(s)
    det = detections(d, s)
    thr = {k: float(v) for k, v in yaml.safe_load((d / "run_config.yaml").read_text())["thresholds_best_f1"].items()}
    per, p = ge.per_image_tables(coco, det, "segm")
    imgs = sorted(coco.getImgIds())
    ap = ge.ap_from(per, imgs, p)
    kept = [x for x in det if x["score"] >= thr[CLS[x["category_id"]]]]
    rows = []
    grp = different(s)
    for k, c in enumerate(p.catIds):
        hit = set()
        o = ge.objects_at(per, c, imgs, thr[CLS[c]])
        f1 = [ge.objects_at(per, c, imgs, t)["F1"] for t in THRS]
        found = other = n = 0
        ious = []
        for i in imgs:
            g = coco.loadAnns(coco.getAnnIds(imgIds=[i], catIds=[c]))
            n += len(g)
            if not g:
                continue
            e = lambda q: {"size": q["segmentation"]["size"], "counts": q["segmentation"]["counts"].encode()}       # noqa: E731
            same = [x for x in kept if x["image_id"] == i and x["category_id"] == c]
            oth = [x for x in kept if x["image_id"] == i and x["category_id"] != c]
            a = mu.iou([e(x) for x in same], [e(x) for x in g], [0] * len(g)) if same else np.zeros((0, len(g)))
            b = mu.iou([e(x) for x in oth], [e(x) for x in g], [0] * len(g)) if oth else np.zeros((0, len(g)))
            sa = a.max(0) if len(same) else np.zeros(len(g))
            sb = b.max(0) if len(oth) else np.zeros(len(g))
            found += int(((sa >= 0.5) | (sb >= 0.5)).sum())
            other += int(((sb >= 0.5) & (sa < 0.5)).sum())
            ious += list(sa[sa >= 0.5])
            hit |= {grp[x["id"]][0] for x, v in zip(g, sa) if v >= 0.5}
        rows.append(dict(category=cat_, model=model, title=title, weights=w, patch_set=s, cls=CLS[c], annotated=n, AP=float(np.nanmean(ap[:, k])), AP50=float(ap[0, k]), AP75=float(ap[5, k]), threshold=thr[CLS[c]],
                         P=o["P"], R=o["R"], F1=o["F1"], TP=o["TP"], FP=o["FP"], FN=o["FN"], best_F1=float(np.nanmax(f1)), best_F1_threshold=float(THRS[int(np.nanargmax(f1))]),
                         found_at_all=found / n if n else float("nan"), called_the_other_class=other / n if n else float("nan"), mean_IoU_of_found=float(np.mean(ious)) if ious else float("nan"),
                         different_objects=len({v[0] for v in grp.values() if v[1] == CLS[c]}), different_found=len({v[0] for v in grp.values() if v[1] == CLS[c]} & hit)))
    return rows, (cat_, model, w, s), per, p


def boot(args):
    """Draws of AP (mean over overlaps) of one result for the given image multisets -> array (draws, classes)."""
    per, p, draws = args
    return np.array([np.nanmean(ge.ap_from(per, dr, p), 0) for dr in draws])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nb", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--reference", default="fm/uni_frozen_raw_rgb")
    ap.add_argument("--also", default="", help="further reference models, comma separated: bootstrap_vs_<model>.csv each (same draws)")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for s in SETS:
        annotation(s)
    R = results()
    with Pool(a.workers) as pool:
        res = pool.map(one, R, chunksize=2)
        rows = [r for x in res for r in x[0]]
        with open(out / "scores.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
        print(len(R), "results scored;", len(rows), "rows")
        if not a.nb:
            return
        rng = np.random.default_rng(0)
        draws = {s: [list(rng.choice(sorted(annotation(s)[0].getImgIds()), len(annotation(s)[1]))) for _ in range(a.nb)] for s in SETS}
        want = [x for x in res if x[1][2] == "averaged"]
        B = pool.map(boot, [(x[2], x[3], draws[x[1][3]]) for x in want], chunksize=1)
    models = sorted({x[1][:2] for x in want})
    P = {(m, g, c): float("nan") for m in models for g in ("SI", "LI", "ALL") for c in CLS}
    D = {}
    bt = {x[1]: b for x, b in zip(want, B)}
    pt = {(r["category"], r["model"], r["patch_set"], r["cls"]): r["AP"] for r in rows if r["weights"] == "averaged"}
    out_rows = []
    for m in models:
        for k, c in enumerate((1, 2)):
            dd = {s: bt[(*m, "averaged", s)][:, k] for s in SETS if (*m, "averaged", s) in bt}
            if len(dd) < len(SETS):
                continue
            g = {"SI": np.mean([dd[s] for s in SI], 0), "LI": np.mean([dd[s] for s in LI], 0)}
            g["ALL"] = (g["SI"] + g["LI"]) / 2
            q = {"SI": np.mean([pt[(*m, s, CLS[c])] for s in SI]), "LI": np.mean([pt[(*m, s, CLS[c])] for s in LI])}
            q["ALL"] = (q["SI"] + q["LI"]) / 2
            for n in g:
                P[(m, n, c)], D[(m, n, c)] = q[n], g[n]
    for number, name in enumerate([a.reference] + [x for x in a.also.split(",") if x]):
        ref, out_rows = tuple(name.split("/")), []
        for (m, n, c), d in sorted(D.items()):
            x = d - D[(ref, n, c)]
            lo, hi = np.nanpercentile(x, [2.5, 97.5])
            clo, chi = np.nanpercentile(d, [2.5, 97.5])
            out_rows.append(dict(category=m[0], model=m[1], group=n, cls=CLS[c], AP=round(P[(m, n, c)], 4), AP_lo=round(clo, 4), AP_hi=round(chi, 4), minus_reference=round(P[(m, n, c)] - P[(ref, n, c)], 4), lo=round(lo, 4), hi=round(hi, 4), reference="/".join(ref)))
        with open(out / ("bootstrap.csv" if number == 0 else f"bootstrap_vs_{ref[1]}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
            w.writeheader()
            w.writerows(out_rows)
    print("bootstrap:", len(out_rows), "rows")


if __name__ == "__main__":
    main()
