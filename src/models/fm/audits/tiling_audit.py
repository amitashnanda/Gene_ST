#!/usr/bin/env python
"""Does the encoder tiling limit the foundation model? An audit of STORED validation predictions (CPU only; nothing is
predicted or trained). It tests whether crypts
which are long, which no single encoder tile contains, or which lie on tile borders are found less often, outlined
worse, scored lower or broken into pieces.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/audits/tiling_audit.py --run runs/fm/v3/<encoder>/<run folder> --name twoscale_s0 \\
        [--other "YOLO26m raw RGB=runs/yolo/v3/P00_s0_<stamp>@eval_iou0.7"]      a model WITHOUT tiles, as a placebo

Writes results/fm/v3/analysis/tiling_audit/<name>/: audit.md (the tables), audit.json, per_object.csv (one row per annotated
object, `best` weights).

How an object is judged. Every annotated crypt / gland of the 245 validation photos is compared with the predictions
of its class whose score reaches the weights file's own validated threshold (best F1, metrics.json): `found` = some
prediction overlaps it with IoU >= 0.5; `iou` = that overlap; `found_low` = the same at a score threshold of 0.3.

The tile grid is the one inference used: tiles of 448 encoder pixels, 50 % overlap, no offset; in photo pixels (0.5 µm)
a fine tile is 448 px with step 224, a coarse tile 896 px with step 448 (src/models/fm/core/stitch.py).

Design of the main test (a natural experiment). Whether a tile contains an object depends on the object's box size and
on where the object happens to lie relative to the grid. The grid starts at the photo's corner, which has nothing to
do with the tissue, so for a given box size containment is as good as random. Its probability is known exactly:
P = p(width) * p(height), p(d) = clip((tile - d) / step, 0, 1). Objects with 0 < P < 1 are compared inside strata of
P (contained against not contained); the strata are pooled with overlap weights, and the 95 % interval comes from
resampling photos (2,000 draws). The same split applied to a model without tiles must give no effect: the placebo.
"""
import argparse
import collections
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pycocotools import mask as mu

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]                # src/models/fm: common, data, engine, ...
from common import load_config, now
from engine import gt_file

CFG = load_config()
FINE, COARSE = (448, 224), (896, 448)                      # (tile, step) in photo pixels (0.5 µm)
LEN_BINS = [0, 150, 224, 320, 448, 5000]
LEN_NAMES = ["< 150 µm", "150 to 224", "224 to 320", "320 to 448", "> 448 µm"]


def n_tiles(n_px, tile, step):
    """As stitch.n_tiles, in photo pixels (a token is tile / 32 px)."""
    tok = tile // 32
    return max(1, math.ceil((math.ceil(n_px / tok) - 32) / 16) + 1)


def contained(a, b, n_px, tile, step):
    return any(k * step <= a and b <= k * step + tile for k in range(n_tiles(n_px, tile, step)))


def propensity(d, tile, step):
    return float(np.clip((tile - d) / step, 0.0, 1.0))


def rle(d):
    s = d["segmentation"]
    return {"size": s["size"], "counts": s["counts"].encode() if isinstance(s["counts"], str) else s["counts"]}


def judge(gt, dets, thr, seams=False):
    """-> DataFrame, one row per annotated object; optionally the error-by-grid-position histograms."""
    by = collections.defaultdict(list)
    for d in dets:
        by[d["image_id"]].append(d)
    rows = []
    H = {k: np.zeros(n, np.float64) for k, n in (("err_c", 8), ("uni_c", 8), ("err_f", 8), ("uni_f", 8))}
    for iid in gt.getImgIds():
        im = gt.imgs[iid]
        h, w = im["height"], im["width"]
        anns = gt.loadAnns(gt.getAnnIds(imgIds=iid))
        if not anns:
            continue
        for cat, cname in ((1, "Crypt"), (2, "Gland")):
            G = [a for a in anns if a["category_id"] == cat]
            if not G:
                continue
            g_rle = [mu.frPyObjects([a["segmentation"][0]], h, w)[0] for a in G]
            g_area = mu.area(g_rle).astype(np.float64)
            D = sorted((d for d in by.get(iid, []) if d["category_id"] == cat and d["score"] >= min(0.3, thr[cname])), key=lambda d: -d["score"])
            d_rle = [rle(d) for d in D]
            sc = np.array([d["score"] for d in D])
            iou = np.asarray(mu.iou(d_rle, g_rle, [0] * len(G))) if D else np.zeros((0, len(G)))
            d_area = mu.area(d_rle).astype(np.float64) if D else np.zeros(0)
            inter = iou * (d_area[:, None] + g_area[None, :]) / (1.0 + iou) if D else iou
            val = sc >= thr[cname]
            for j, a in enumerate(G):
                p = np.asarray(a["segmentation"][0], np.float32).reshape(-1, 2)
                (_, _), (rw, rh), _ = cv2.minAreaRect(p)
                x1, y1, x2, y2 = float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())
                bw, bh = x2 - x1, y2 - y1
                col = iou[:, j] if D else np.zeros(0)
                kv = int(np.argmax(np.where(val, col, -1))) if val.any() else -1
                kl = int(np.argmax(col)) if len(col) else -1
                iv = float(col[kv]) if kv >= 0 else 0.0
                # pieces: predictions that lie mostly inside this object and cover a real part of it
                parts = int(((inter[:, j] / np.maximum(d_area, 1) >= 0.5) & (inter[:, j] / g_area[j] >= 0.1) & val).sum()) if D else 0
                # merged: the prediction that found it also swallows another annotated object of the class
                merged = bool(kv >= 0 and iv >= 0.5 and (inter[kv] / g_area >= 0.5).sum() >= 2)
                rows.append(dict(image_id=iid, uid=im["extra"]["uid"], group=f"{im['extra']['set']}|{im['extra']['group']}", domain=im["extra"]["domain"],
                                 cls=cname, long_um=max(rw, rh) * 0.5, box_w=bw, box_h=bh, at_photo_border=min(x1, y1, w - x2, h - y2) < 4,
                                 in_fine=contained(x1, x2, w, *FINE) and contained(y1, y2, h, *FINE),
                                 in_coarse=contained(x1, x2, w, *COARSE) and contained(y1, y2, h, *COARSE),
                                 p_fine=propensity(bw, *FINE) * propensity(bh, *FINE), p_coarse=propensity(bw, *COARSE) * propensity(bh, *COARSE),
                                 iou=iv, found=iv >= 0.5, found_low=bool(len(col) and col[kl] >= 0.5), score=float(sc[kl]) if kl >= 0 and col[kl] >= 0.5 else np.nan,
                                 pieces=parts, merged=merged))
                if seams and cat == 1 and iv >= 0.5 and not rows[-1]["at_photo_border"]:   # where, relative to the tile grid, do outline errors lie?
                    # (crypts cut by the photo border are left out: the first grid line lies on the photo's edge)
                    g = mu.decode(g_rle[j]).astype(bool)
                    d = mu.decode(d_rle[kv]).astype(bool)
                    ys, xs = np.nonzero(g | d)
                    e = (g ^ d)[ys, xs]
                    for key, step in (("c", COARSE[1]), ("f", FINE[1])):
                        dist = np.minimum(np.minimum(xs % step, step - xs % step), np.minimum(ys % step, step - ys % step))   # to the nearest tile border line
                        b = np.minimum((dist * 8 // (step // 2)).astype(int), 7)
                        H["uni_" + key] += np.bincount(b, minlength=8)
                        H["err_" + key] += np.bincount(b, weights=e, minlength=8)
    return pd.DataFrame(rows), H


def table(df, by):
    g = df.groupby(by, observed=True)
    out = pd.DataFrame({"objects": g.size(), "found": g.found.mean(), "found at score 0.3": g.found_low.mean(),
                        "outline IoU >= 0.75": g.apply(lambda x: (x.iou >= 0.75).mean()), "median IoU of found": g.apply(lambda x: x.iou[x.found].median()),
                        "mean score of found": g.score.mean(), "in pieces": g.apply(lambda x: (x.pieces >= 2).mean()), "merged with a neighbour": g.merged.mean()})
    return out


def stratified(df, flag, prop, metrics, nb=2000, seed=0):
    """Effect of `flag` (inside a tile) on each metric, inside strata of its known probability `prop`; photos resampled.
    -> {metric: (difference inside - not inside, low, high)}, numbers of objects."""
    d = df[(df[prop] > 0) & (df[prop] < 1)].reset_index(drop=True)
    stratum = np.minimum((d[prop].to_numpy() * 5).astype(int), 4)
    inside = d[flag].to_numpy().astype(bool)
    vals = {m: d[m].to_numpy().astype(np.float64) for m in metrics}

    def effect(idx):
        st, ins = stratum[idx], inside[idx]
        out = {}
        for m in metrics:
            v = vals[m][idx]
            num = den = 0.0
            for k in range(5):
                a, b = v[(st == k) & ins], v[(st == k) & ~ins]
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if len(a) and len(b):
                    wgt = len(a) * len(b) / (len(a) + len(b))
                    num += wgt * (a.mean() - b.mean())
                    den += wgt
            out[m] = num / den if den else np.nan
        return out

    point = effect(np.arange(len(d)))
    rng = np.random.default_rng(seed)
    groups = [g.to_numpy() for _, g in d.groupby("image_id").groups.items()]       # photos are resampled, with all their objects
    draws = {m: [] for m in metrics}
    for _ in range(nb):
        e = effect(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]))
        for m in metrics:
            draws[m].append(e[m])
    return {m: (point[m], *np.nanpercentile(draws[m], [2.5, 97.5])) for m in metrics}, int(inside.sum()), int((~inside).sum())


def md(df, digits=3):
    f = lambda v: "–" if isinstance(v, float) and v != v else (f"{v:.{digits}f}" if isinstance(v, float) else str(v))  # noqa: E731
    idx = df.index.names if isinstance(df.index, pd.MultiIndex) else [df.index.name or ""]
    head = [str(n) for n in idx] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(v) for v in (i if isinstance(i, tuple) else (i,))] + [f(v) for v in r.values]) + " |")
    return "\n".join(lines)


def load(run, ev, name):
    f = run / ev / name
    return json.loads((f / "predictions_val.json").read_text()), json.loads((f / "metrics.json").read_text())["best_f1_threshold"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="foundation-model run folder (eval/<weights>/predictions_val.json)")
    ap.add_argument("--weights", default="best")
    ap.add_argument("--other", action="append", default=[], help='NAME=run[@scoring folder][:weights]: a model without tiles (placebo)')
    ap.add_argument("--nb", type=int, default=2000)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    from genest import evaluation as ge
    gt = ge.load_gt(gt_file(CFG, "val"))
    run = Path(a.run).resolve()
    out = Path(CFG["paths"]["results"]) / "analysis" / "tiling_audit" / a.name
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    METRICS = ["found", "found_low", "iou", "q75", "score", "split"]
    LAB = {"found": "found (share)", "found_low": "found at score 0.3 (share)", "iou": "overlap with the annotation (IoU, 0 if not found)",
           "q75": "outline IoU >= 0.75 (share)", "score": "score of the prediction that found it", "split": "predicted in pieces (share)"}

    def prep(df):
        df = df.copy()
        df["q75"] = df.iou >= 0.75
        df["split"] = df.pieces >= 2
        df["length"] = pd.cut(df.long_um, LEN_BINS, labels=LEN_NAMES)
        return df

    dets, thr = load(run, "eval", a.weights)
    T, H = judge(gt, dets, thr, seams=True)
    T = prep(T)
    T.to_csv(out / "per_object.csv", index=False)
    C = T[T.cls == "Crypt"]
    res = {"created": now(), "run": str(run), "weights": a.weights, "thresholds": thr, "objects": {"crypts": int(len(C)), "glands": int((T.cls == "Gland").sum())}}
    L = [f"# Tiling audit of {run.name}, `{a.weights}` ({now()})", "",
         f"Stored predictions on the 245 validation photos; score thresholds crypt {thr['Crypt']}, gland {thr['Gland']} (the file's best-F1 thresholds). "
         f"{len(C):,} annotated crypts, {int((T.cls == 'Gland').sum()):,} glands. `found` = a prediction of the class overlaps the object with IoU >= 0.5. "
         "Tile grid of inference: fine tiles 224 µm (step 112 µm), coarse tiles 448 µm (step 224 µm). Written by `src/models/fm/audits/tiling_audit.py`.", "",
         "## 1. How many objects does a single tile contain?", "",
         md(T.groupby("cls").apply(lambda x: pd.Series({"objects": len(x), "inside one fine tile": x.in_fine.mean(), "inside one coarse tile": x.in_coarse.mean(),
                                                        "longer than a coarse tile (448 µm)": (x.long_um > 448).mean()}))), "",
         "## 2. Crypts by length", "", md(table(C, "length")), "",
         "## 3. Crypts by containment in one coarse tile", "", md(table(C, "in_coarse")), "",
         "## 4. Crypts by containment in one fine tile", "", md(table(C, "in_fine")), "",
         "## 5. Crypts by domain", "", md(table(C, "domain")), "",
         "## 6. Crypts at the photo border (cut by the photo itself)", "", md(table(C, "at_photo_border")), "",
         "## 6b. How long are the crypts of each domain?", "",
         md(C.groupby("domain").apply(lambda x: pd.Series({"crypts": len(x), "median length (µm)": x.long_um.median(), "90th percentile (µm)": x.long_um.quantile(0.9),
                                                             "longer than 320 µm": (x.long_um > 320).mean(), "inside one coarse tile": x.in_coarse.mean(),
                                                             "found": x.found.mean(), "found at score 0.3": x.found_low.mean()})), 1), ""]
    # ---- the natural experiment
    L += ["## 7. Does containment in a tile matter? Objects of the same box size, inside a tile against not inside", "",
          "Only objects whose box size makes containment a matter of position (probability strictly between 0 and 1). Difference = inside a tile minus "
          "not inside, pooled over five strata of that probability; 95 % interval from resampling photos. A positive difference would mean that a tile "
          "which contains the whole object helps.", ""]
    rows = []
    res["experiment"] = {}
    models = [("foundation model", T)]
    seam_other = {}
    for o in a.other:
        nm, _, spec = o.partition("=")
        r, _, w = spec.partition(":")
        rr, _, ev = r.partition("@")
        d2, t2 = load(Path(rr).resolve(), ev or "eval", w or "best")
        T2, H2 = judge(gt, d2, t2, seams=True)
        models.append((nm.strip() + " (no tiles: placebo)", prep(T2)))
        seam_other[nm.strip() + " (no tiles: placebo)"] = H2
        res.setdefault("placebo", {})[nm.strip()] = {"thresholds": t2}
    for mname, df in models:
        for cls in ("Crypt", "Gland"):
            for flag, prop, tname in (("in_coarse", "p_coarse", "coarse tile (448 µm)"), ("in_fine", "p_fine", "fine tile (224 µm)")):
                eff, n1, n0 = stratified(df[df.cls == cls], flag, prop, METRICS, nb=a.nb)
                res["experiment"][f"{mname}|{cls}|{tname}"] = {"inside": n1, "not_inside": n0, **{m: [float(v) for v in eff[m]] for m in METRICS}}
                for m in METRICS:
                    rows.append({"Model": mname, "Class": cls, "Tile": tname, "Inside / not inside": f"{n1} / {n0}", "Measure": LAB[m],
                                 "Difference": f"{eff[m][0]:+.3f}", "95 % interval": f"[{eff[m][1]:+.3f}, {eff[m][2]:+.3f}]"})
    E = pd.DataFrame(rows)
    L += [md(E.set_index("Model")), ""]
    # ---- outline errors by position in the grid
    L += ["## 8. Where do outline errors of found crypts lie relative to the tile grid?", "",
          "Share of wrong pixels (inside the annotation or the prediction, not both) among the pixels of both, by distance to the nearest tile border line. "
          "With 50 % overlap a border line of one tile is the centre line of its neighbours, so both ends of the scale are special positions; "
          "an effect of the grid would show as a slope or a bump.", ""]
    seam = {}
    for key, step, nm in (("c", COARSE[1], "coarse grid (lines every 224 µm)"), ("f", FINE[1], "fine grid (lines every 112 µm)")):
        edges = [f"{int(i * step / 16 * 0.5)} to {int((i + 1) * step / 16 * 0.5)} µm" for i in range(8)]
        cols = {"foundation model": H["err_" + key] / np.maximum(H["uni_" + key], 1)}
        for mname, H2 in seam_other.items():
            cols[mname] = H2["err_" + key] / np.maximum(H2["uni_" + key], 1)
        cols["pixels (millions, foundation model)"] = H["uni_" + key] / 1e6
        seam[nm] = {k: dict(zip(edges, [float(x) for x in v])) for k, v in cols.items()}
        r = cols["foundation model"]
        L += [f"**{nm}**: wrong-pixel share", "", md(pd.DataFrame(cols, index=pd.Index(edges, name="distance to the nearest tile border line"))), "",
              f"Foundation model, range over the eight bins: {r.min():.4f} to {r.max():.4f} (mean {r.mean():.4f}). The model without tiles shows what a "
              "profile looks like when no tile grid exists.", ""]
    res["seam_profile"] = seam
    # ---- other models: the same tables
    for mname, df in models[1:]:
        Cc = df[df.cls == "Crypt"]
        gap = pd.DataFrame({"foundation model: found": C.groupby("length", observed=True).found.mean(), "this model: found": Cc.groupby("length", observed=True).found.mean(),
                            "foundation model: found at score 0.3": C.groupby("length", observed=True).found_low.mean(),
                            "this model: found at score 0.3": Cc.groupby("length", observed=True).found_low.mean(),
                            "foundation model: outline IoU >= 0.75": C.groupby("length", observed=True).q75.mean(), "this model: outline IoU >= 0.75": Cc.groupby("length", observed=True).q75.mean()})
        L += [f"## 9. The same tables for {mname}", "", "Side by side, by crypt length:", "", md(gap), "", "By length:", "", md(table(Cc, "length")), "", "By containment in one coarse tile of the foundation model's grid "
              "(this model has no tiles, so any difference here is a property of the objects, not of tiling):", "", md(table(Cc, "in_coarse")), ""]
    # ---- error budget
    miss = C[~C.found]
    bud = pd.Series({"all missed crypts (validated threshold)": len(miss), "of them H&E ileum": int((miss.domain == "he_ileum").sum()),
                     "of them at the photo border": int(miss.at_photo_border.sum()), "of them shorter than 150 µm": int((miss.long_um < 150).sum()),
                     "of them found at a score threshold of 0.3 (seen, but scored low)": int(miss.found_low.sum()),
                     "of them longer than 320 µm AND inside no coarse tile": int(((miss.long_um > 320) & ~miss.in_coarse).sum()),
                     "of them inside no coarse tile (any length)": int((~miss.in_coarse).sum())})
    res["missed"] = {k: int(v) for k, v in bud.items()}
    res["expected_missed_outside_coarse_if_tiling_were_neutral"] = float(len(miss) * (~C.in_coarse).mean())
    L += ["## 10. Where the missed crypts are", "", md(pd.DataFrame({"crypts": bud})), "",
          f"For comparison: {(~C.in_coarse).mean():.1%} of all crypts lie inside no coarse tile, so about {len(miss) * (~C.in_coarse).mean():.0f} of the "
          f"{len(miss)} missed ones would be expected there if tiling made no difference.", ""]
    (out / "audit.md").write_text("\n".join(L) + "\n")
    (out / "audit.json").write_text(json.dumps(res, indent=1))
    print("\n".join(L))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
