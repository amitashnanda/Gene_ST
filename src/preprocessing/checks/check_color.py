#!/usr/bin/env python
"""Are the two Reinhard-normalized image sets of the protocol proper? A second look at reinhard_ihc_0.5um and
reinhard_he_0.5um, measured again from the stored PNGs and independent of the builder's own tables. CPU only; the image
sets are only read.

  cd Gene_ST
  /path/to/envs/spatial/bin/python src/preprocessing/checks/check_color.py [--workers 64] [--limit N]

check_dataset.py already showed that the stored pixels equal the Reinhard formula, that glass is neutral and how much is
clipped. This script asks what the formula DOES to the photos:
  1. target reached?   lαβ mean and SD of the tissue pixels of every normalized photo against the target; photos whose
                       source statistics are pooled per scanned slide or donor reach it as a slide, not one by one
  2. clipping          tissue pixels at 0 or 255 in any channel, before and after
  3. glass             colour of the glass region after normalization (must be neutral 240)
  4. contrast          the stretch factors (target SD / source SD); SD of lightness (CIELAB L*) after / before; colour
                       distance between the darkest tissue (nuclei) and the mid-density tissue after / before
  5. structure         correlation of lightness before and after over the tissue pixels (a pure colour mapping keeps
                       the order of light and dark)
  6. harmonization     spread of the photos' mean tissue colour (CIELAB) before and after, within a stain and between
                       the stains
  7. black marks       near-black pixels (scale bars, pen marks: all channels <= 16) among the tissue pixels. The lαβ
                       space is logarithmic, so a few of them widen a photo's SD a lot and the mapping then squeezes the
                       real tissue: the SD with and without them, per photo and per pooled slide; for the affected
                       photos with their own statistics a picture of what leaving the marks out would give
Tissue pixels = the pixels the source statistics use (stained, outside the glass region: color.prepare + stats_mask on
the raw photo), the same pixel set for raw and both normalized copies.

Writes <derived>/qa/color_check/: per_image.csv (every number per photo), report.md (tables), sheets/ (raw | IHC
target | H&E target for typical photos of every set and for the extreme ones).
"""
import argparse
import csv
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import color  # noqa: E402
from genest.config import derived, load_config  # noqa: E402
from genest.io import png_rgb  # noqa: E402

CFG = load_config()
CC = CFG["color"]
VAR = CFG["variants"]
RAW = derived(CFG, VAR["raw"])
OUT = {"ihc": derived(CFG, VAR["reinhard_ihc"]), "he": derived(CFG, VAR["reinhard_he"])}
QA = derived(CFG, "qa", "color_check")
NAMES = ("raw", "ihc", "he")
LAB = ("l", "a", "b")
BLACK = 16                                           # all channels <= this: a black mark, not tissue
INFLATED = 1.10                                      # SD with the marks / SD without them, from which a photo is listed


def cie(px):
    """uint8 RGB (..., 3) -> CIELAB L*, a*, b* (float32)."""
    return cv2.cvtColor(np.ascontiguousarray(px, np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def work(t):
    raw = png_rgb(RAW / t["rel"])
    prep = color.prepare(raw, CC)
    m, frac = color.stats_mask(prep, CC)
    glass = prep["wg"] > 0.5
    od = prep["od"][m]
    q85, q30, q70 = np.quantile(od, [0.85, 0.30, 0.70])
    dark, mid = od >= q85, (od >= q30) & (od <= q70)
    n = int(m.sum())
    sub = np.random.default_rng(0).choice(n, 200000, replace=False) if n > 200000 else np.arange(n)
    out = dict(uid=t["uid"], n_px=n, stained_fraction=round(frac, 4), glass_fraction=round(float(glass.mean()), 4))
    l_raw = None
    for name in NAMES:
        img = raw if name == "raw" else png_rgb(OUT[name] / t["rel"])
        if img.shape != raw.shape:
            raise RuntimeError(f"{t['uid']}: {name} copy has another size")
        px = img[m]
        lab = color.rgb_to_lab(px[None])[0]
        mu, sd = lab.mean(0), lab.std(0)
        c = cie(px[None])[0]
        for k, ch in enumerate(LAB):
            out[f"{name}_mu_{ch}"], out[f"{name}_sd_{ch}"] = float(mu[k]), float(sd[k])
        out[f"{name}_sat"] = float(((px == 0) | (px == 255)).any(1).mean())
        out[f"{name}_L"], out[f"{name}_A"], out[f"{name}_B"] = (float(v) for v in c.mean(0))
        out[f"{name}_sdL"] = float(c[:, 0].std())
        out[f"{name}_dE"] = float(np.linalg.norm(c[dark].mean(0) - c[mid].mean(0)))
        if name == "raw":
            l_raw = c[sub, 0]
            black = px.max(1) <= BLACK                                   # black marks among the tissue pixels
            out["black_fraction"], out["zero_fraction"] = float(black.mean()), float((px.max(1) == 0).mean())
            keep = lab[~black] if (~black).sum() > 100 else lab
            out["n0_px"] = int(len(keep))
            for k, ch in enumerate(LAB):
                out[f"raw0_mu_{ch}"], out[f"raw0_sd_{ch}"] = float(keep[:, k].mean()), float(keep[:, k].std())
        else:
            out[f"{name}_r"] = float(np.corrcoef(l_raw, c[sub, 0])[0, 1])
        if glass.mean() >= 0.01:
            g = np.median(img[glass], 0)
            out[f"{name}_glass_level"], out[f"{name}_glass_spread"] = float(g.mean()), float(g.max() - g.min())
    return out


def repair_sheet(job):
    """raw | stored copy to the IHC target | the same mapping with the black marks left out of the statistics."""
    uid, rel, label, path, mu0, sd0, tmu, tsd = job
    raw = png_rgb(RAW / rel)
    prep = color.prepare(raw, CC)
    lo, hi = CC["rolloff_od"]
    fixed, _ = color.reinhard_protected(raw, color.rgb_to_lab(raw), np.array(mu0), np.array(sd0), np.array(tmu), np.array(tsd), prep,
                                        glass=CC["glass_target"], od_lo=lo, od_hi=hi)
    panels = []
    for img, title in ((raw, "raw"), (png_rgb(OUT["ihc"] / rel), "to the IHC target, as stored"), (fixed, "to the IHC target, black marks left out of the statistics")):
        img = img[..., ::-1]
        k = 720 / max(img.shape[:2])
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
        img = cv2.copyMakeBorder(img, 26, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(img)
    row = np.concatenate(panels, 1)
    row = cv2.copyMakeBorder(row, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(row, f"{uid}: {label}"[:150], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 160), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), row, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path.name


def sheet(job):
    uid, rel, label, path = job
    panels = []
    for name, title in (("raw", "raw"), ("ihc", "to the IHC target"), ("he", "to the H&E target")):
        img = png_rgb((RAW if name == "raw" else OUT[name]) / rel)[..., ::-1]
        k = 720 / max(img.shape[:2])
        img = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
        img = cv2.copyMakeBorder(img, 26, 0, 0, 6, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(img, title, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(img)
    row = np.concatenate(panels, 1)
    row = cv2.copyMakeBorder(row, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(row, f"{uid}: {label}"[:150], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 160), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), row, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return path.name


def q(v, p):
    v = np.asarray([x for x in v if x is not None and x == x], float)
    return float(np.percentile(v, p)) if len(v) else float("nan")


def tab(head, rows):
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, help="only every k-th photo so that about N are measured (a quick look)")
    a = ap.parse_args()
    if not str(derived(CFG)).rstrip("/").endswith("/v3"):
        raise SystemExit(f"config {CFG['_path']}: not protocol v3")
    tgt = json.loads(derived(CFG, "references", "targets.json").read_text())
    T = {v: (np.array(tgt[v]["mu"]), np.array(tgt[v]["sd"])) for v in ("ihc", "he")}
    st = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "reinhard_stats.csv"), newline=""))}
    tasks = [dict(uid=u, rel=f"images/{st[u]['split']}/{u}.png") for u in sorted(st)]
    if a.limit:
        tasks = tasks[::max(1, len(tasks) // a.limit)]
    QA.joinpath("sheets").mkdir(parents=True, exist_ok=True)
    for old in QA.joinpath("sheets").glob("*.jpg"):       # this script's own pictures of an earlier call
        old.unlink()
    t0 = time.time()
    with Pool(a.workers) as pool:
        res = pool.map(work, tasks, chunksize=4)
    print(f"{len(res)} photos measured in {time.time() - t0:.0f} s", flush=True)
    R = []
    for r in res:
        s = st[r["uid"]]
        r.update(set=s["set"], stain=s["stain"], domain=s["domain"], split=s["split"], scope=s["scope"], group=s["group"])
        src_sd = np.array([float(s[f"src_sd_{c}"]) for c in LAB])
        for v in ("ihc", "he"):
            g = T[v][1] / src_sd
            for k, c in enumerate(LAB):
                r[f"{v}_gain_{c}"] = float(g[k])
        R.append(r)
    cols = list(dict.fromkeys(k for r in R for k in r))
    with open(QA / "per_image.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(R)

    key = lambda r: (r["stain"], r["set"])  # noqa: E731
    groups = sorted({key(r) for r in R})
    gname = lambda k: f"{k[1]} ({'H&E' if k[0] == 'HE' else k[0]})"  # noqa: E731
    f3, f2, pc = (lambda v: f"{v:.3f}"), (lambda v: f"{v:.2f}"), (lambda v: f"{100 * v:.2f} %")
    md = [f"# Colour check of the Reinhard-normalized image sets of protocol v3 ({time.strftime('%Y-%m-%d %H:%M')})", "",
          f"{len(R)} photos of `{RAW.name}` and their copies `{OUT['ihc'].name}` (to the IHC target) and `{OUT['he'].name}` (to the H&E target), measured "
          "again from the stored PNGs by `src/preprocessing/checks/check_color.py`. Tissue pixels = stained pixels outside the glass region of the raw photo, the "
          "same pixels in all three copies. Every number per photo: `per_image.csv`. Pictures: `sheets/`.", "",
          "## 1. The two targets", "",
          "lαβ statistics of tissue pixels (Ruderman colour space; l = lightness, α = yellow against blue, β = red against green).", ""]
    md += tab(["Target", "mean l", "mean α", "mean β", "SD l", "SD α", "SD β", "From"],
              [[n, *(f3(x) for x in T[v][0]), *(f3(x) for x in T[v][1]), src] for n, v, src in
               (("IHC", "ihc", "the first version's IHC reference image"), ("H&E", "he", "training H&E photos: median per source (UniToPatho, GTEx, Dataverse H&E), averaged"))]) + [""]

    # ---- 1. target reached
    md += ["## 2. Do the normalized photos reach the target?", "",
           "Photos with their own source statistics must reach it one by one. Photos whose statistics are pooled per scanned slide or donor reach it as a "
           "slide; a single photo of such a slide keeps its difference to the slide's average, by design. Deviations are in units of the target's SD.", ""]
    rows = []
    for v in ("ihc", "he"):
        for scope, label in (("image", "own statistics (per photo)"), ("group", "pooled per slide or donor: each photo"), ("pooled", "pooled per slide or donor: each slide")):
            if scope == "pooled":
                by = {}
                for r in R:
                    if r["scope"] == "group":
                        by.setdefault(r["group"], []).append(r)
                dev_mu, rat_sd = [], []
                for g in by.values():
                    n = np.array([x["n_px"] for x in g], float)
                    mu = np.array([[x[f"{v}_mu_{c}"] for c in LAB] for x in g])
                    sd = np.array([[x[f"{v}_sd_{c}"] for c in LAB] for x in g])
                    pm = (n[:, None] * mu).sum(0) / n.sum()
                    ps = np.sqrt(np.maximum((n[:, None] * (sd ** 2 + mu ** 2)).sum(0) / n.sum() - pm ** 2, 0))
                    dev_mu.append(np.abs(pm - T[v][0]) / T[v][1])
                    rat_sd.append(ps / T[v][1])
                n_items = len(by)
            else:
                sel = [r for r in R if r["scope"] == scope]
                dev_mu = [np.abs(np.array([r[f"{v}_mu_{c}"] for c in LAB]) - T[v][0]) / T[v][1] for r in sel]
                rat_sd = [np.array([r[f"{v}_sd_{c}"] for c in LAB]) / T[v][1] for r in sel]
                n_items = len(sel)
            dm, rs = np.array(dev_mu), np.array(rat_sd)
            rows.append([{"ihc": "IHC", "he": "H&E"}[v], label, n_items,
                         " / ".join(f2(np.median(dm[:, k])) for k in range(3)), " / ".join(f2(np.percentile(dm[:, k], 95)) for k in range(3)),
                         " / ".join(f2(dm[:, k].max()) for k in range(3)),
                         " / ".join(f"{np.percentile(rs[:, k], 2.5):.2f} to {np.percentile(rs[:, k], 97.5):.2f}" for k in range(3))])
    md += tab(["Target", "Photos", "n", "|mean − target| in target SDs, median (l / α / β)", "95th percentile", "largest", "SD after / target SD, central 95 % (l / α / β)"], rows) + [""]

    # ---- 2. clipping
    md += ["## 3. Clipped tissue pixels", "", "Share of tissue pixels with a channel at 0 or 255 (median / 95th percentile / largest photo).", ""]
    rows = []
    for k in groups:
        sel = [r for r in R if key(r) == k]
        rows.append([gname(k), len(sel)] + [f"{pc(q([r[f'{n}_sat'] for r in sel], 50))} / {pc(q([r[f'{n}_sat'] for r in sel], 95))} / {pc(max(r[f'{n}_sat'] for r in sel))}" for n in NAMES])
    md += tab(["Set (stain)", "n", "raw", "to the IHC target", "to the H&E target"], rows) + [""]

    # ---- 3. glass
    gl = [r for r in R if "raw_glass_level" in r]
    md += ["## 4. Glass after normalization", "", f"{len(gl)} photos have at least 1 % glass. Level = mean of the three channels of the glass region's median colour; spread = largest minus smallest channel.", ""]
    md += tab(["Copy", "Level: median (smallest to largest)", "Spread: median (largest)"],
              [[{"raw": "raw", "ihc": "to the IHC target", "he": "to the H&E target"}[n],
                f"{q([r[f'{n}_glass_level'] for r in gl], 50):.0f} ({min(r[f'{n}_glass_level'] for r in gl):.0f} to {max(r[f'{n}_glass_level'] for r in gl):.0f})",
                f"{q([r[f'{n}_glass_spread'] for r in gl], 50):.0f} ({max(r[f'{n}_glass_spread'] for r in gl):.0f})"] for n in NAMES]) + [""]

    # ---- 4. contrast
    md += ["## 5. What the mapping does to contrast", "",
           "Stretch factor = target SD / source SD (1 = unchanged, below 1 = the photo's range is compressed, above 1 = stretched). Lightness contrast = SD of "
           "CIELAB L* over the tissue, after / before. Nuclei contrast = CIELAB colour distance between the darkest 15 % of the tissue and its mid-density part, "
           "after / before. Each cell: median (smallest to largest photo).", ""]
    rows = []
    for k in groups:
        sel = [r for r in R if key(r) == k]
        for v in ("ihc", "he"):
            cell = lambda vals: f"{q(vals, 50):.2f} ({min(vals):.2f} to {max(vals):.2f})"  # noqa: E731
            rows.append([gname(k), {"ihc": "IHC", "he": "H&E"}[v], len(sel)] + [cell([r[f"{v}_gain_{c}"] for r in sel]) for c in LAB]
                        + [cell([r[f"{v}_sdL"] / r["raw_sdL"] for r in sel]), cell([r[f"{v}_dE"] / max(r["raw_dE"], 1e-6) for r in sel])])
    md += tab(["Set (stain)", "Target", "n", "Stretch l", "Stretch α", "Stretch β", "Lightness contrast after / before", "Nuclei contrast after / before"], rows) + [""]

    # ---- 5. structure
    md += ["## 6. Is the structure kept?", "", "Correlation of lightness (L*) before and after over the tissue pixels of a photo; 1 = the order of light and dark is unchanged.", ""]
    md += tab(["Copy", "median", "1st percentile", "smallest", "photos below 0.98"],
              [[{"ihc": "to the IHC target", "he": "to the H&E target"}[v], f"{q([r[f'{v}_r'] for r in R], 50):.4f}", f"{q([r[f'{v}_r'] for r in R], 1):.4f}",
                f"{min(r[f'{v}_r'] for r in R):.4f}", sum(r[f"{v}_r"] < 0.98 for r in R)] for v in ("ihc", "he")]) + [""]

    # ---- 6. harmonization
    md += ["## 7. Does it bring the photos together?", "",
           "Spread = SD over the photos of their mean tissue colour, in CIELAB units (L* / a* / b*); the last column is the colour distance between the average "
           "IHC photo and the average H&E photo. A normalization that works makes both small.", ""]
    rows = []
    for n in NAMES:
        c = lambda sel: np.array([[r[f"{n}_L"], r[f"{n}_A"], r[f"{n}_B"]] for r in sel])  # noqa: E731
        ih, he = c([r for r in R if r["stain"] == "IHC"]), c([r for r in R if r["stain"] == "HE"])
        al = c(R)
        rows.append([{"raw": "raw", "ihc": "to the IHC target", "he": "to the H&E target"}[n]] + [" / ".join(f"{x:.1f}" for x in arr.std(0)) for arr in (ih, he, al)]
                    + [f"{np.linalg.norm(ih.mean(0) - he.mean(0)):.1f}"])
    md += tab(["Copy", f"Spread within IHC photos ({sum(r['stain'] == 'IHC' for r in R)})", f"Spread within H&E photos ({sum(r['stain'] == 'HE' for r in R)})", "Spread over all photos", "Distance IHC to H&E"], rows) + [""]

    # ---- 7. black marks in the statistics
    infl = lambda r: max(r[f"raw_sd_{c}"] / max(r[f"raw0_sd_{c}"], 1e-9) for c in LAB)  # noqa: E731
    own = sorted((r for r in R if r["scope"] == "image" and infl(r) >= INFLATED), key=lambda r: -infl(r))
    by = {}
    for r in R:
        if r["scope"] == "group":
            by.setdefault(r["group"], []).append(r)

    def pooled(g, pre, nkey):
        n = np.array([x[nkey] for x in g], float)
        mu = np.array([[x[f"{pre}_mu_{c}"] for c in LAB] for x in g])
        sd = np.array([[x[f"{pre}_sd_{c}"] for c in LAB] for x in g])
        pm = (n[:, None] * mu).sum(0) / n.sum()
        return pm, np.sqrt(np.maximum((n[:, None] * (sd ** 2 + mu ** 2)).sum(0) / n.sum() - pm ** 2, 0))
    grp = []
    for gname_, g in by.items():
        a_, b_ = pooled(g, "raw", "n_px")[1], pooled(g, "raw0", "n0_px")[1]
        if (a_ / b_).max() >= INFLATED:
            grp.append((gname_, g, a_ / b_))
    grp.sort(key=lambda x: -x[2].max())
    md += ["## 8. Black marks in the statistics", "",
           f"Near-black pixels (all channels ≤ {BLACK}: scale bars, pen marks) among the tissue pixels. The colour space is logarithmic, so they count far "
           "more than their number: the photo's SD is widened and the mapping then squeezes the real tissue into a small part of the range. "
           f"Listed: SD with the marks at least {INFLATED:.2f} times the SD without them, in any channel.", "",
           f"- Photos with any near-black tissue pixel: {sum(r['black_fraction'] > 0 for r in R)} of {len(R)}; with a pure-black pixel (0, 0, 0): {sum(r['zero_fraction'] > 0 for r in R)}.",
           f"- **Photos with their own statistics that are affected: {len(own)}.** Slides or donors with pooled statistics that are affected: {len(grp)} of {len(by)} "
           f"({sum(len(g) for _, g, _ in grp)} photos).", ""]
    if own:
        md += tab(["Photo", "Set (stain)", "Split", "Near-black tissue pixels", "SD with / without the marks (l / α / β)", "Lightness correlation after (IHC / H&E target)"],
                  [[r["uid"], gname(key(r)), r["split"], f"{100 * r['black_fraction']:.3f} %", " / ".join(f"{r[f'raw_sd_{c}'] / max(r[f'raw0_sd_{c}'], 1e-9):.2f}" for c in LAB),
                    f"{r['ihc_r']:.3f} / {r['he_r']:.3f}"] for r in own]) + [""]
    if grp:
        md += tab(["Slide or donor (pooled statistics)", "Set (stain)", "Photos", "Photos with marks", "SD with / without the marks (l / α / β)"],
                  [[n_, gname(key(g[0])), len(g), sum(x["black_fraction"] > 0 for x in g), " / ".join(f"{v:.2f}" for v in ratio)] for n_, g, ratio in grp]) + [""]

    # ---- outliers and sheets
    pick = {}

    def add(uid, label):
        pick.setdefault(uid, []).append(label)
    for k in groups:
        sel = sorted(r["uid"] for r in R if key(r) == k)
        for i in (len(sel) // 3, 2 * len(sel) // 3):
            add(sel[i], "typical")
    extremes = []
    for v, vn in (("ihc", "IHC"), ("he", "H&E")):
        for r in sorted(R, key=lambda r: -r[f"{v}_sat"])[:4]:
            add(r["uid"], f"most clipped to {vn} ({pc(r[f'{v}_sat'])})")
            extremes.append([r["uid"], gname(key(r)), f"most clipped, {vn} target", pc(r[f"{v}_sat"])])
        for r in sorted(R, key=lambda r: -max(r[f"{v}_gain_{c}"] for c in LAB))[:4]:
            g = max(r[f"{v}_gain_{c}"] for c in LAB)
            add(r["uid"], f"largest stretch to {vn} (x {g:.1f})")
            extremes.append([r["uid"], gname(key(r)), f"largest stretch, {vn} target", f"× {g:.1f}"])
        for r in sorted(R, key=lambda r: min(r[f"{v}_gain_{c}"] for c in LAB))[:4]:
            g = min(r[f"{v}_gain_{c}"] for c in LAB)
            add(r["uid"], f"strongest compression to {vn} (x {g:.2f})")
            extremes.append([r["uid"], gname(key(r)), f"strongest compression, {vn} target", f"× {g:.2f}"])
        for r in sorted(R, key=lambda r: r[f"{v}_r"])[:4]:
            add(r["uid"], f"lowest lightness correlation to {vn} ({r[f'{v}_r']:.3f})")
            extremes.append([r["uid"], gname(key(r)), f"lowest lightness correlation, {vn} target", f"{r[f'{v}_r']:.3f}"])
    md += ["## 9. The extreme photos", "", "The four photos at each end; each has a picture in `sheets/`.", ""] + tab(["Photo", "Set (stain)", "Why", "Value"], extremes) + [""]
    rel = {t["uid"]: t["rel"] for t in tasks}
    jobs = [(u, rel[u], f"{st[u]['set']} ({st[u]['stain']}); " + "; ".join(lab), QA / "sheets" / f"{'typical' if lab == ['typical'] else 'extreme'}_{u}.jpg") for u, lab in sorted(pick.items())]
    rjobs = [(r["uid"], rel[r["uid"]], f"{st[r['uid']]['set']}; SD with / without black marks x {infl(r):.1f}", QA / "sheets" / f"blackmarks_{r['uid']}.jpg",
              [r[f"raw0_mu_{c}"] for c in LAB], [r[f"raw0_sd_{c}"] for c in LAB], T["ihc"][0].tolist(), T["ihc"][1].tolist()) for r in own[:12]]
    with Pool(min(a.workers, 16)) as pool:
        made = pool.map(sheet, jobs)
        fixed = pool.map(repair_sheet, rjobs)
    md += ["## 10. Pictures", "", f"`sheets/`: {len(made)} pictures, each raw | to the IHC target | to the H&E target: two typical photos of every set and stain "
           "(`typical_<photo>.jpg`) and the extreme photos of section 9 (`extreme_<photo>.jpg`); "
           f"{len(fixed)} pictures `blackmarks_<photo>.jpg` for the photos of section 8 with their own statistics: raw | stored copy | the same mapping "
           "with the black marks left out of the statistics (a preview; no stored image was changed).", ""]
    (QA / "report.md").write_text("\n".join(md))
    print(f"written: {QA / 'report.md'}; {len(made)} sheets; per_image.csv with {len(R)} rows")


if __name__ == "__main__":
    main()
