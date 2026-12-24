#!/usr/bin/env python
"""How far does the annotation agree with itself? Patches overlap (and the three small-intestine sets show the same tissue), so many objects
were annotated in two patches. CPU.   $PY src/benchmark/visium/visium_annotation_consistency.py --out results/benchmark/v3/visium_20261125/annotation

Every annotated object is taken to slide pixels. For two overlapping patches P, Q: an object of P that lies completely inside both patches (at least
10 µm from either frame) is looked for in Q: found = an object of the same class with overlap (IoU) >= 0.5; also: same place but other class, and the
overlap of the pairs found. Both directions. Pairs of one set (same sitting) and pairs of different sets are counted apart.
mean_over_IoU_levels = the share found again, averaged over the overlap levels 0.50 to 0.95: the number to hold against a model's AP50:95 (agreement.csv; the
groups SI and LI: ceiling.csv).
Also written: the number of different objects per set after removing the copies from overlapping patches (rule of merge_duplicates)."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box
from shapely.validation import make_valid

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
import patch_sets as ps  # noqa: E402
from genest.photo.infer_patches import merge_duplicates  # noqa: E402

CLS = {1: "Crypt", 2: "Gland"}
SETS = [s for s, v in ps.SETS.items() if v["annotation"]]
LEVELS = np.arange(0.5, 0.96, 0.05)
SLIDE_UM = {"small_intestine/A1.jpg": 0.1725, "large_intestine/A1_LI.jpg": 1.193, "large_intestine/A2_LI.jpg": 1.2}


def load(s):
    """[(patch, frame rectangle, [(class, polygon in slide pixels, touches the frame)])] of one set."""
    d = ps.DATA / ps.SETS[s]["annotation"]
    J = json.loads((d / "_annotations.coco.json").read_text())
    rows = {r["patch_name"]: r for r in csv.DictReader(open(d / "metadata" / "name_map.csv"))}
    out = []
    for im in J["images"]:
        r = rows[im["file_name"]]
        x0, y0, sx, sy = float(r["x"]), float(r["y"]), float(r["scale_x"]), float(r["scale_y"])
        objs = []
        for a in J["annotations"]:
            if a["image_id"] == im["id"]:
                xy = np.array(a["segmentation"][0], float).reshape(-1, 2)
                touch = bool(xy[:, 0].min() <= 2 or xy[:, 1].min() <= 2 or xy[:, 0].max() >= im["width"] - 2 or xy[:, 1].max() >= im["height"] - 2)
                p = Polygon(xy * [sx, sy] + [x0, y0])
                objs.append((a["category_id"], p if p.is_valid else make_valid(p).buffer(0), touch, xy * [sx, sy] + [x0, y0]))
        out.append((im["file_name"], box(x0, y0, x0 + float(r["w"]), y0 + float(r["h"])), objs))
    return out


def iou(a, b):
    i = a.intersection(b).area
    return i / (a.area + b.area - i) if i else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = {s: load(s) for s in SETS}
    rows, uniq, pool = [], [], {}
    for s1 in SETS:
        for s2 in SETS:
            if ps.SETS[s1]["slide"] != ps.SETS[s2]["slide"] or s2 < s1 and False:
                continue
            um = SLIDE_UM[ps.SETS[s1]["slide"]]
            m = 10 / um
            for c in CLS:
                n = f = o = part = 0
                v, every = [], []
                for p, rp, op in D[s1]:
                    for q, rq, oq in D[s2]:
                        if s1 == s2 and p == q:
                            continue
                        inner = rp.buffer(-m).intersection(rq.buffer(-m))
                        if inner.is_empty:
                            continue
                        for k, g, _, _ in op:
                            if k == c and inner.contains(g):
                                n += 1
                                best = max(((iou(g, h), kk) for kk, h, _, _ in oq), default=(0, 0))
                                same = max((iou(g, h) for kk, h, _, _ in oq if kk == c), default=0)
                                cover = max((g.intersection(h).area / min(g.area, h.area) for kk, h, _, _ in oq), default=0)
                                every.append(same)
                                if same >= 0.5:
                                    f += 1
                                    v.append(same)
                                elif best[0] >= 0.5:
                                    o += 1
                                elif cover >= 0.5:
                                    part += 1
                if n:
                    g = ("LI" if s1.startswith("large") else "SI", "same set" if s1 == s2 else "different sets", CLS[c])
                    pool.setdefault(g, []).extend(every)
                    rows.append(dict(annotated_in=s1, looked_for_in=s2, same_set=s1 == s2, cls=CLS[c], objects=n, found_same_class=f, other_class_same_outline=o, overlaps_but_outline_differs=part, nothing_there=n - f - o - part,
                                     share_found=round(f / n, 3), mean_IoU_of_found=round(float(np.mean(v)), 3) if v else "", share_IoU_above_0_75=round(float(np.mean(np.array(v) >= .75)), 3) if v else "",
                                     mean_over_IoU_levels=round(float(np.mean([np.mean(np.array(every) >= t - 1e-9) for t in LEVELS])), 3)))
    for s in SETS:
        inst = [{"row": {"id": f"{p}_{i}", "patch": p, "class": CLS[k], "score": 1.0, "touches_patch_border": int(t)}, "feat": None, "ring": [list(x) for x in xy]} for p, _, objs in D[s] for i, (k, _, t, xy) in enumerate(objs)]
        u, _ = merge_duplicates(inst)
        uniq.append(dict(patch_set=s, patches=len(D[s]), annotated_crypts=sum(x["row"]["class"] == "Crypt" for x in inst), annotated_glands=sum(x["row"]["class"] == "Gland" for x in inst),
                         different_crypts=sum(r["class"] == "Crypt" for r in u), different_glands=sum(r["class"] == "Gland" for r in u)))
    ceil = [dict(group=g[0], pairs=g[1], cls=g[2], objects=len(x), found_again_at_0_50=round(float(np.mean(np.array(x) >= 0.5)), 3), mean_over_IoU_levels=round(float(np.mean([np.mean(np.array(x) >= t - 1e-9) for t in LEVELS])), 3)) for g, x in sorted(pool.items())]
    for n, L in (("agreement.csv", rows), ("ceiling.csv", ceil), ("different_objects.csv", uniq)):
        with open(out / n, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(L[0]))
            w.writeheader()
            w.writerows(L)
    for r in uniq:
        print(r)
    for r in ceil:
        print(r)
    for r in rows[:0]:
        print({k: (v.replace("small_intestine_", "SI_").replace("large_intestine_", "LI_") if isinstance(v, str) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
