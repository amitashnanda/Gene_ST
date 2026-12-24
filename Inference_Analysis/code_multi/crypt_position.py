#!/usr/bin/env python
"""Step 6 (test): does a spot come from the bottom, the middle or the top of its crypt? CPU, env sc_model.
As small_intestine_A1/code/crypt_position.py (same geometry, scores and test), with the sample's values: its genes of the crypt axis (small intestine: base and villus
genes, as A1; large intestine: base and surface genes), its region map, and the crypts tested: the annotated crypts where the slide is annotated, otherwise the
crypts of the final model (Hibou-L frozen, raw RGB, averaged weights), which include false ones.

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/sc_model/bin/python code_multi/crypt_position.py [--all]

Two independent readings per spot and crypt:
1. GEOMETRY. Axis = long axis of the smallest rectangle around the outline; its deep end = the end nearer to deep tissue and farther from the lumen side on the slide's
   region map (small intestine: deep = lymphoid, muscle, loose tissue; lumen = glass and villi; large intestine: deep = lymphoid and other tissue; lumen = glass).
   Position t = 0 at the deep end (base) and 1 at the opening, from the spot's centre; zone = thirds. `certain` = the two ends differ by more than 30 µm in depth.
2. EXPRESSION, not using any outline: base genes and top genes (villus or surface), mean z score per spot; axis score = top - base.
If both are right, the axis score must rise with t inside a crypt. Crypts that touch the patch frame and copies from overlapping patches are left out of the test.
-> summary/crypt_position_test.csv, crypt_position_test.md, crypt_position_test.png; with --all: summary/crypt_positions_all.csv.gz (every model's crypts)."""
import argparse
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import anndata as ad  # noqa: E402
import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import ndimage as nd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from shapely.geometry import Point, Polygon, box  # noqa: E402
from shapely.affinity import affine_transform  # noqa: E402
from shapely.validation import make_valid  # noqa: E402

from common import ANNOTATED, ANNOTATION, CFG, DATA, RESULTS, SETS, SPOTS, SUMMARY, TITLE, UM_PER_PX, to_patch  # noqa: E402

warnings.filterwarnings("ignore")
Image.MAX_IMAGE_PIXELS = None
COL = {"bottom": "#2a78d6", "middle": "#eda100", "top": "#e0243a"}
G = CFG["genes"]
RADIUS = json.loads((DATA / "spatial" / "scalefactors_json.json").read_text())["spot_diameter_fullres"] / 2
A = ad.read_h5ad(SPOTS / "spots_clustered.h5ad")
BASE = [g for g in G["base"] if g in A.var_names]
TOP = [g for g in G["top"] if g in A.var_names]
MISSING = [g for g in G["base"] + G["top"] if g not in A.var_names]
X = A[:, BASE + TOP].to_df()
Z = (X - X.mean()) / X.std()
S = pd.DataFrame(dict(base=Z[BASE].mean(1), villus=Z[TOP].mean(1), cluster=A.obs["cluster"].astype(str).values), index=A.obs_names)    # column name 'villus' kept from A1 = the top genes
S["axis_score"] = S["villus"] - S["base"]
XY = pd.DataFrame(A.obsm["spatial"].astype(float), index=A.obs_names, columns=["x", "y"])
R = CFG["regions"]
MAP = np.load(R["file"]) if str(R["file"]).endswith(".npy") else np.array(Image.open(R["file"]))
K = R["k"]                                                                 # slide pixels per pixel of the region map
TO_DEEP, TO_LUMEN = nd.distance_transform_edt(~np.isin(MAP, R["deep"])) * K, nd.distance_transform_edt(~np.isin(MAP, R["lumen"])) * K
SOURCE = ("annotated crypts", ANNOTATION[0], ANNOTATION[1], "reference") if ANNOTATED else ("crypts of the final model (Hibou-L frozen, raw RGB, averaged weights; no annotation on this slide, so false crypts are included)", *CFG["final_model"])


def at(M, p):
    return float(M[min(MAP.shape[0] - 1, max(0, int(p[1] / K))), min(MAP.shape[1] - 1, max(0, int(p[0] / K)))])


def axis_of(polys):
    """Outlines -> (shape, deep end, unit vector to the opening, lower and upper end along it, difference in depth of the ends in µm); None if too small."""
    g = [Polygon(q) for q in polys if len(q) >= 3]
    g = [x if x.is_valid else make_valid(x).buffer(0) for x in g]
    g = [y for x in g for y in (x.geoms if hasattr(x, "geoms") else [x]) if y.area > 0]
    if not g:
        return None
    g = max(g, key=lambda x: x.area)
    c = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
    e = [np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])]
    a, b = ((c[0] + c[3]) / 2, (c[1] + c[2]) / 2) if e[0] >= e[1] else ((c[0] + c[1]) / 2, (c[2] + c[3]) / 2)
    v = [at(TO_DEEP, p) - at(TO_LUMEN, p) for p in (a, b)]                         # small = deep
    if v[0] > v[1]:
        a, b, v = b, a, v[::-1]
    u = (b - a) / np.linalg.norm(b - a)
    pr = (np.array(g.exterior.coords) - a) @ u
    return g, a, u, pr.min(), pr.max(), (v[1] - v[0]) * UM_PER_PX


def positions(polys):
    """Spots of one crypt -> rows (barcode, t, zone, shares)."""
    ax = axis_of(polys)
    if ax is None:
        return []
    g, a, u, lo, hi, gap = ax
    b = g.bounds
    near = XY[(XY.x > b[0] - RADIUS) & (XY.x < b[2] + RADIUS) & (XY.y > b[1] - RADIUS) & (XY.y < b[3] + RADIUS)]
    # crypt turned so that the axis runs along x from 0 (deep) to 1 (opening) in units of its length
    turn = lambda s: affine_transform(s, [u[0], u[1], -u[1], u[0], -(u @ a) - lo, u[1] * a[0] - u[0] * a[1]])                # noqa: E731
    t, L = turn(g), hi - lo
    thirds = [box(-1e6, -1e6, L / 3, 1e6), box(L / 3, -1e6, 2 * L / 3, 1e6), box(2 * L / 3, -1e6, 1e6, 1e6)]
    out = []
    for n, p in near.iterrows():
        o = turn(Point(p.x, p.y).buffer(RADIUS))
        i = t.intersection(o)
        if i.area <= 0:
            continue
        k = [i.intersection(x).area / o.area for x in thirds]
        pos = (o.centroid.x) / L
        out.append(dict(barcode=n, position=round(float(pos), 4), zone="bottom" if pos < 1 / 3 else "middle" if pos < 2 / 3 else "top", share_in_crypt=round(sum(k), 4), share_bottom=round(k[0], 4), share_middle=round(k[1], 4), share_top=round(k[2], 4),
                        certain=int(gap > 30), crypt_length_um=round(L * UM_PER_PX, 1), **{c: (round(float(v), 4) if c != "cluster" else v) for c, v in S.loc[n].items()}))
    return out


def test():
    rows = []
    _, cat, model, w = SOURCE
    for s in SETS:
        J = json.loads((RESULTS / cat / model / w / s / "crypts_slide.json").read_text())
        for q in J["patches"]:
            for d in q["detections"]:
                if d["touches_patch_border"] or d.get("duplicate_of"):
                    continue
                rows += [dict(patch_set=s, patch_name=q["patch_name"], crypt_id=d["detection_id"], **r) for r in positions(d["segmentation_wsi"])]
    D = pd.DataFrame(rows)
    D.to_csv(SUMMARY / "crypt_position_test.csv", index=False)
    D["crypt"] = D.patch_set + "|" + D.patch_name + "|" + D.crypt_id.astype(str)
    n = up = nc = upc = 0
    for _, q in D[D.share_in_crypt >= 0.1].groupby("crypt"):
        if len(q) >= 3 and q.position.max() - q.position.min() >= 0.4:
            ok = spearmanr(q.position, q.axis_score).statistic > 0
            n, up = n + 1, up + ok
            if q.certain.iloc[0]:
                nc, upc = nc + 1, upc + ok
    pct = lambda a, b: f"{100 * a / b:.0f} %" if b else "–"                                                                       # noqa: E731
    Lm = [f"# Where in the crypt does a spot lie? Test on the {SOURCE[0].split(' (')[0]} of {TITLE} ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"Crypts tested: {SOURCE[0]}. {D.crypt.nunique()} crypts (not cut by a patch frame, copies from overlapping patches once), {len(D)} crypt-spot pairs; a spot lies with "
          f"{100 * D.share_in_crypt.median():.0f} % of its circle inside the crypt (median); crypt length {D.groupby('crypt').crypt_length_um.first().median():.0f} µm (median).", "",
          f"- **Geometry and expression agree:** in {up} of {n} crypts with at least three spots spread over the axis ({pct(up, n)}) the expression goes from base genes to {G['top_word']} genes "
          f"from the deep end to the opening; {upc} of {nc} where the depth of the two ends differs clearly on the region map.",
          f"- Rank correlation of the position with the axis score over all pairs: {spearmanr(D.position, D.axis_score).statistic:.2f} (base genes {spearmanr(D.position, D.base).statistic:.2f}, "
          f"{G['top_word']} genes {spearmanr(D.position, D.villus).statistic:.2f}).", "",
          f"| Zone (third of the crypt) | Crypt-spot pairs | Base genes (z) | {G['top_word'].capitalize()} genes (z) | {G['top_word'].capitalize()} minus base | Clusters of the spots |", "|---|---|---|---|---|---|"]
    for k in ("bottom", "middle", "top"):
        q = D[D.zone == k]
        Lm.append(f"| {k} | {len(q)} | {q.base.mean():+.2f} | {q.villus.mean():+.2f} | {q.axis_score.mean():+.2f} | " + ", ".join(f"{c.replace('Cluster_', '')}: {100 * x:.0f} %" for c, x in q.cluster.value_counts(normalize=True).head(5).items()) + " |")
    Lm += ["", f"{G['base_name'].capitalize()}: {', '.join(BASE)}. {G['top_name'].capitalize()}: {', '.join(TOP)}." + (f" Not measured on this slide: {', '.join(MISSING)}." if MISSING else "")
           + f" z scores over the {A.n_obs:,} spots of the slide.", "",
           "What the clusters are: `cluster_markers.md` (marker genes per cluster).", "",
           "**Limits:** a spot (55 µm, circle used 65 µm) covers a quarter to a third of a crypt and usually lies partly outside it, so thirds are the finest step; spots of neighbouring crypts "
           "are shared; the region map is approximate (about 50 to 100 µm at its edges)" + ("." if ANNOTATED else "; the crypts tested are predictions, false ones included (no annotation on this slide).")]
    (SUMMARY / "crypt_position_test.md").write_text("\n".join(Lm) + "\n")
    print("\n".join(Lm[2:12]))
    picture(D)


def picture(D):
    """Three crypts with their spots coloured by zone, and the gene scores by zone."""
    _, cat, model, w = SOURCE
    fig = plt.figure(figsize=(22, 7))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 0.9, 0.9])
    c = [q for _, q in D[(D.certain == 1) & (D.patch_set != "old_patches")].groupby("crypt") if set(q.zone) == {"bottom", "middle", "top"} and 4 <= len(q) <= 8 and q.crypt_length_um.iloc[0] > 180]
    c = sorted(c, key=lambda q: -spearmanr(q.position, q.axis_score).statistic)[:12]
    pick = [c[i] for i in (0, len(c) // 2, len(c) - 1)] if len(c) >= 3 else c
    for j, q in enumerate(pick):
        s, pn, k = q.patch_set.iloc[0], q.patch_name.iloc[0], q.crypt_id.iloc[0]
        J = json.loads((RESULTS / cat / model / w / s / "crypts_slide.json").read_text())
        p = next(x for x in J["patches"] if x["patch_name"] == pn)
        d = next(x for x in p["detections"] if x["detection_id"] == k)
        info = p["patch_info"]
        img = np.array(Image.open(p["patch_image"]).convert("RGB"))
        g, a, u, lo, hi, _ = axis_of(d["segmentation_wsi"])
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(img)
        o = np.array(to_patch(np.array(g.exterior.coords), info))
        ax.add_patch(mp.Polygon(o, fill=False, edgecolor="yellow", linewidth=2.5))
        e = np.array(to_patch([a + u * lo, a + u * hi], info))
        ax.annotate("", xy=e[1], xytext=e[0], arrowprops=dict(arrowstyle="-|>", color="black", lw=2.5))
        r = RADIUS * info["output_width"] / info["original_width"]
        for _, w_ in q.iterrows():
            x, y = to_patch([XY.loc[w_.barcode].to_numpy()], info)[0]
            ax.add_patch(mp.Circle((x, y), r, facecolor=COL[w_.zone], alpha=0.55, edgecolor="white", linewidth=2))
            ax.text(x, y, f"{w_.position:.2f}", ha="center", va="center", fontsize=11, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.8, edgecolor="none"))
        m = 1.4 * r
        ax.set_xlim(o[:, 0].min() - 2 * m, o[:, 0].max() + 2 * m)
        ax.set_ylim(o[:, 1].max() + 2 * m, o[:, 1].min() - 2 * m)
        ax.set_title(f"{'annotated' if ANNOTATED else 'predicted'} crypt, {q.crypt_length_um.iloc[0]:.0f} µm\narrow: base to opening; number: position", fontsize=11)
        ax.axis("off")
    for j, (k, t) in enumerate((("base", f"Base genes ({', '.join(BASE[:2])}, ...)"), ("villus", f"{G['top_word'].capitalize()} genes ({', '.join(TOP[:2])}, ...)"))):
        ax = fig.add_subplot(gs[0, 3 + j])
        for i, zz in enumerate(("bottom", "middle", "top")):
            v = D[D.zone == zz][k].to_numpy()
            ax.boxplot(v, positions=[i], widths=0.55, showfliers=False, patch_artist=True, boxprops=dict(facecolor=COL[zz], alpha=0.55), medianprops=dict(color="black"))
            ax.scatter(i + np.random.default_rng(0).uniform(-0.18, 0.18, len(v)), v, s=8, color=COL[zz], alpha=0.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["bottom", "middle", "top"], fontsize=12)
        ax.set_title(t, fontsize=12)
        ax.set_ylabel("mean z score of the spot", fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(SUMMARY / "crypt_position_test.png", dpi=110, bbox_inches="tight", facecolor="white")
    plt.close()


def every():
    rows = []
    for p in sorted(RESULTS.glob("*/*/*/*/crypts_slide.json")):
        J = json.loads(p.read_text())
        for q in J["patches"]:
            for d in q["detections"]:
                rows += [dict(category=J["category"], model=J["model"], weights=J["weights"], patch_set=J["patch_set"], patch_name=q["patch_name"], crypt_id=d["detection_id"],
                              right=int((d.get("annotation") or {}).get("right", False)) if ANNOTATED else "", **r) for r in positions(d["segmentation_wsi"])]
    pd.DataFrame(rows).to_csv(SUMMARY / "crypt_positions_all.csv.gz", index=False)
    print(len(rows), "crypt-spot pairs written")


if __name__ == "__main__":
    pa = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pa.add_argument("--all", action="store_true")
    a_ = pa.parse_args()
    SUMMARY.mkdir(parents=True, exist_ok=True)
    test()
    if a_.all:
        every()
