#!/usr/bin/env python
"""Two more image sets of protocol v3, put together from the Reinhard copies that exist (CPU):

  reinhard_stain_0.5um     every photo mapped to the target of ITS OWN stain: IHC photos to the IHC reference
                           (as in reinhard_ihc_0.5um), H&E photos to the H&E target (as in reinhard_he_0.5um)
  reinhard_he_fix_0.5um    every photo mapped to the H&E target, as reinhard_he_0.5um

Both with the BLACK-MARK FIX. The lαβ colour space is logarithmic, so a few near-black pixels (a
scale bar, ink) widen a photo's SD a lot, and the mapping then squeezes the real tissue. Here the source statistics of
a photo (or of a pooled slide) leave out the near-black pixels (all channels <= 16) WHEN they widen an SD by 10 % or
more; only those photos are computed again, with the same formula and the same targets (color.reinhard_protected).

Nothing that exists is changed:
  * a photo that needs no fix is a relative LINK to its stored copy in reinhard_ihc_0.5um or reinhard_he_0.5um
    (not one pixel is computed again);
  * the fixed photos are new files inside the new set;
  * coco/train.json and coco/val.json link to the raw set's files, the ground truth of every image set.
The sets hold what the whole-photo models read (images/, coco/); no YOLO labels or lists.

  cd Gene_ST
  /path/to/envs/spatial/bin/python src/preprocessing/training_data/build_stain_sets.py [--workers 64] [--redo]

Writes <derived>/reinhard_stain_0.5um/, <derived>/reinhard_he_fix_0.5um/ (each: images/{train,val}/, coco/, README.md,
sources.csv) and <derived>/qa/stain_sets/ (report.md, pictures of the fixed photos: raw | stored copy | fixed copy).
"""
import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import color  # noqa: E402
from genest.config import derived, load_config  # noqa: E402
from genest.io import png_rgb, save_png  # noqa: E402

CFG = load_config()
CC = CFG["color"]
VAR = CFG["variants"]
RAW = derived(CFG, VAR["raw"])
OLD = {"ihc": derived(CFG, VAR["reinhard_ihc"]), "he": derived(CFG, VAR["reinhard_he"])}
SETS = {"reinhard_stain": "each photo to the target of its own stain (IHC photos: IHC reference; H&E photos: H&E target)",
        "reinhard_he_fix": "every photo to the H&E target"}
QA = derived(CFG, "qa", "stain_sets")
LAB = ("l", "a", "b")
BLACK = 16            # all channels <= this: a black mark, not tissue
WIDENED = 1.10        # SD with the marks / SD without them from which a photo (or pooled slide) is computed again


def target_of(set_name, stain):
    """Which target ('ihc' | 'he') a photo of this stain gets in a set."""
    return "he" if set_name == "reinhard_he_fix" or stain == "HE" else "ihc"


def sums(t):
    """Sufficient statistics of the tissue pixels of a raw photo, with and without the near-black ones."""
    raw = png_rgb(RAW / t["rel"])
    prep = color.prepare(raw, CC)
    m, _ = color.stats_mask(prep, CC)
    px = raw[m]
    lab = color.rgb_to_lab(px[None])[0]
    keep = px.max(1) > BLACK
    if keep.sum() < 100:
        keep[:] = True
    a, b = lab, lab[keep]
    return t["uid"], (int(len(a)), a.sum(0), (a * a).sum(0)), (int(len(b)), b.sum(0), (b * b).sum(0)), float(1 - keep.mean())


def fix(job):
    """The photo mapped again with the statistics that leave the black marks out; one file per target asked for."""
    t, mu, sd, targets, outs = job
    raw = png_rgb(RAW / t["rel"])
    prep = color.prepare(raw, CC)
    lab = color.rgb_to_lab(raw)
    lo, hi = CC["rolloff_od"]
    m, _ = color.stats_mask(prep, CC)
    tissue = m & (raw.max(-1) > BLACK)
    res = {}
    for v, (tm, ts) in targets.items():
        out, clipped = color.reinhard_protected(raw, lab, mu, sd, tm, ts, prep, glass=CC["glass_target"], od_lo=lo, od_hi=hi)
        for p in outs[v]:
            save_png(p, out)
        o = color.rgb_to_lab(out[tissue][None])[0]
        g0 = cv2.cvtColor(np.ascontiguousarray(raw[tissue][None], np.float32) / 255.0, cv2.COLOR_RGB2LAB)[0, :, 0]
        g1 = cv2.cvtColor(np.ascontiguousarray(out[tissue][None], np.float32) / 255.0, cv2.COLOR_RGB2LAB)[0, :, 0]
        old = png_rgb(OLD[v] / t["rel"])
        g2 = cv2.cvtColor(np.ascontiguousarray(old[tissue][None], np.float32) / 255.0, cv2.COLOR_RGB2LAB)[0, :, 0]
        res[v] = dict(clipped=float(clipped), mu=o.mean(0).tolist(), sd=o.std(0).tolist(), r_new=float(np.corrcoef(g0, g1)[0, 1]),
                      r_old=float(np.corrcoef(g0, g2)[0, 1]))
    return t["uid"], res


def picture(job):
    uid, rel, v, new_path, label, path = job
    panels = []
    for img, title in ((png_rgb(RAW / rel), "raw"), (png_rgb(OLD[v] / rel), f"stored copy ({OLD[v].name})"), (png_rgb(new_path), "fixed copy (black marks left out of the statistics)")):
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


def pooled(items):
    n = sum(s[0] for s in items)
    s1, s2 = np.sum([s[1] for s in items], 0), np.sum([s[2] for s in items], 0)
    mu = s1 / n
    return mu, np.sqrt(np.maximum(s2 / n - mu * mu, 0.0))


def link(dst, src):
    """dst -> src as a relative link (dst's folder is made); an existing dst is replaced."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(os.path.relpath(src, dst.parent), dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--redo", action="store_true", help="build again over sets that exist (only what this script wrote is replaced)")
    a = ap.parse_args()
    root = derived(CFG)
    if not str(root).rstrip("/").endswith("/v3"):
        raise SystemExit(f"config {CFG['_path']}: not protocol v3")
    for k in SETS:
        if k not in VAR:
            raise SystemExit(f"{CFG['_path']}: variants has no entry '{k}'")
        d = derived(CFG, VAR[k])
        if d.exists() and any(d.iterdir()) and not a.redo:
            raise SystemExit(f"{d} exists: nothing written (--redo builds it again)")
    tg = json.loads(derived(CFG, "references", "targets.json").read_text())
    T = {v: (np.array(tg[v]["mu"]), np.array(tg[v]["sd"])) for v in ("ihc", "he")}
    st = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "reinhard_stats.csv"), newline=""))}
    tasks = [dict(uid=u, rel=f"images/{st[u]['split']}/{u}.png") for u in sorted(st)]
    rel = {t["uid"]: t["rel"] for t in tasks}
    missing = [f"{d.name}/{t['rel']}" for d in (RAW, OLD["ihc"], OLD["he"]) for t in tasks if not (d / t["rel"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} stored copies are missing, e.g. {missing[:3]}")

    t0 = time.time()
    with Pool(a.workers) as pool:
        S = {u: (full, nob, bf) for u, full, nob, bf in pool.map(sums, tasks, chunksize=4)}
    print(f"statistics of {len(S)} raw photos measured again in {time.time() - t0:.0f} s", flush=True)

    # the statistics the stored copies were made with must come out again (same pixels, same formula)
    units = {}                                              # unit = one photo, or one pooled slide / donor
    for u, r in st.items():
        units.setdefault(("group", r["group"]) if r["scope"] == "group" else ("image", u), []).append(u)
    worst, use = 0.0, {}
    for key, us in units.items():
        mu, sd = pooled([S[u][0] for u in us])
        mu0, sd0 = pooled([S[u][1] for u in us])
        src_mu = np.array([float(st[us[0]][f"src_mu_{c}"]) for c in LAB])
        src_sd = np.array([float(st[us[0]][f"src_sd_{c}"]) for c in LAB])
        worst = max(worst, float(np.abs(mu - src_mu).max()), float(np.abs(sd - src_sd).max()))
        if (sd / np.maximum(sd0, 1e-12)).max() >= WIDENED:
            use[key] = (mu0, sd0, sd / sd0, us)
    if worst > 1e-4:
        raise SystemExit(f"the source statistics measured here differ from tables/reinhard_stats.csv by up to {worst:.2e}: the stored copies were made "
                         "with other pixels or settings; nothing written")
    print(f"source statistics equal the stored ones (largest difference {worst:.1e}); units to compute again: {len(use)}", flush=True)
    fixed = {u: key for key, (_, _, _, us) in use.items() for u in us}

    paths = {k: derived(CFG, VAR[k]) for k in SETS}
    jobs = []
    for u in sorted(fixed):
        mu0, sd0, _, _ = use[fixed[u]]
        need = {}
        for k in SETS:
            need.setdefault(target_of(k, st[u]["stain"]), []).append(paths[k] / rel[u])
        for ps in need.values():
            for p in ps:
                p.parent.mkdir(parents=True, exist_ok=True)
                if p.is_symlink():
                    p.unlink()
        jobs.append((dict(uid=u, rel=rel[u]), mu0, sd0, {v: T[v] for v in need}, need))
    with Pool(min(a.workers, max(1, len(jobs)))) as pool:
        F = dict(pool.map(fix, jobs)) if jobs else {}

    rows = {k: [] for k in SETS}
    for k, d in paths.items():
        for u in sorted(st):
            v = target_of(k, st[u]["stain"])
            if u not in fixed:
                link(d / rel[u], OLD[v] / rel[u])
            rows[k].append(dict(uid=u, split=st[u]["split"], set=st[u]["set"], stain=st[u]["stain"], target=v, fixed=int(u in fixed),
                                pixels="computed again for this set (black-mark fix)" if u in fixed else f"link to {OLD[v].name}/{rel[u]}"))
        for split in ("train", "val"):
            link(d / "coco" / f"{split}.json", RAW / "coco" / f"{split}.json")
        with open(d / "sources.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[k][0]))
            w.writeheader()
            w.writerows(rows[k])

    # ---- checks on what was written
    problems = []
    for k, d in paths.items():
        for u in sorted(st):
            p = d / rel[u]
            v = target_of(k, st[u]["stain"])
            if not p.is_file():
                problems.append(f"{k}: {rel[u]} does not resolve")
            elif u in fixed:
                if p.is_symlink():
                    problems.append(f"{k}: {rel[u]} should be a file of its own")
            elif Path(os.path.realpath(p)) != Path(os.path.realpath(OLD[v] / rel[u])):
                problems.append(f"{k}: {rel[u]} points to {os.path.realpath(p)}")
        for split in ("train", "val"):
            if (d / "coco" / f"{split}.json").read_bytes() != (RAW / "coco" / f"{split}.json").read_bytes():
                problems.append(f"{k}: coco/{split}.json is not the raw set's file")
    for u, res in F.items():                                # tissue of a fixed photo (black marks left out) against its target
        for v, x in res.items():
            dev = np.abs(np.array(x["mu"]) - T[v][0]) / T[v][1]
            rat = np.array(x["sd"]) / T[v][1]
            x["dev"], x["rat"] = float(dev.max()), (float(rat.min()), float(rat.max()))
            if st[u]["scope"] == "image" and (dev.max() > 0.25 or rat.min() < 0.8 or rat.max() > 1.25):
                problems.append(f"{u} to {v}: tissue statistics miss the target (mean off by {dev.max():.2f} SD, SD ratio {rat.min():.2f} to {rat.max():.2f})")
    if problems:
        raise SystemExit("PROBLEMS:\n  " + "\n  ".join(problems[:20]))

    QA.mkdir(parents=True, exist_ok=True)
    for old in QA.glob("*.jpg"):
        old.unlink()
    name_of = {"ihc": "IHC reference", "he": "H&E target"}
    pics = []
    for u in sorted(fixed):
        own = target_of("reinhard_stain", st[u]["stain"])
        for v in sorted(F[u]):
            k = "reinhard_stain" if v == own else "reinhard_he_fix"
            pics.append((u, rel[u], v, paths[k] / rel[u], f"{st[u]['set']} ({st[u]['stain']}, {st[u]['split']}); to the {name_of[v]} (as in {paths[k].name})",
                         QA / f"fixed_{u}_to_{v}.jpg"))
    with Pool(min(a.workers, max(1, len(pics)))) as pool:
        made = pool.map(picture, pics) if pics else []

    n = {k: {(r["stain"], r["target"]): 0 for r in rows[k]} for k in SETS}
    for k in SETS:
        for r in rows[k]:
            n[k][(r["stain"], r["target"])] += 1
    md = [f"# Image sets reinhard_stain_0.5um and reinhard_he_fix_0.5um ({time.strftime('%Y-%m-%d %H:%M')})", "",
          "Built by `src/preprocessing/training_data/build_stain_sets.py` from the stored Reinhard copies; nothing that existed was changed. A photo that needs no fix is a "
          "link to its stored copy; a fixed photo is a new file.", "",
          "| Set | What | IHC photos | H&E photos | Links | Computed again |", "|---|---|---|---|---|---|"]
    for k, what in SETS.items():
        md.append(f"| `{paths[k].name}` | {what} | " + "; ".join(f"{c} to the {v.upper() if v == 'ihc' else 'H&E'} target" for (s, v), c in sorted(n[k].items()) if s == "IHC") + " | "
                  + "; ".join(f"{c} to the {v.upper() if v == 'ihc' else 'H&E'} target" for (s, v), c in sorted(n[k].items()) if s == "HE")
                  + f" | {sum(1 - r['fixed'] for r in rows[k])} | {sum(r['fixed'] for r in rows[k])} |")
    md += ["", f"## Black-mark fix: {len(fixed)} photos", "",
           f"Near-black pixels (all channels ≤ {BLACK}) are left out of the source statistics where they widen an SD by {round(100 * (WIDENED - 1))} % or more. "
           f"Checked for every photo with its own statistics and every pooled slide or donor ({len(units)} units).", "",
           "| Photo | Set, stain, split | Near-black tissue pixels | SD with / without the marks (l / α / β) | Lightness correlation with raw: stored copy → fixed copy | "
           "Fixed copy against its target: mean off (in target SDs); SD ratio | Clipped in the fixed copy |",
           "|---|---|---|---|---|---|---|"]
    for u in sorted(fixed):
        ratio = use[fixed[u]][2]
        md.append(f"| {u} | {st[u]['set']}, {st[u]['stain']}, {st[u]['split']} | {100 * S[u][2]:.3f} % | " + " / ".join(f"{x:.2f}" for x in ratio) + " | "
                  + "; ".join(f"{name_of[v]} {x['r_old']:.3f} → {x['r_new']:.3f}" for v, x in sorted(F[u].items())) + " | "
                  + "; ".join(f"{name_of[v]} {x['dev']:.3f}; {x['rat'][0]:.2f} to {x['rat'][1]:.2f}" for v, x in sorted(F[u].items())) + " | "
                  + "; ".join(f"{name_of[v]} {100 * x['clipped']:.2f} %" for v, x in sorted(F[u].items())) + " |")
    md += ["", f"Training photos computed again: {sum(st[u]['split'] == 'train' for u in fixed)}. Pictures (raw, stored copy, fixed copy): {len(made)} files "
           "`fixed_<photo>_to_<ihc|he>.jpg` in this folder.", "",
           "## Checks", "", f"- every one of the {len(st)} photos resolves in both sets; every link points to the stored copy of the right target;",
           "- `coco/train.json` and `coco/val.json` are the raw set's files;",
           f"- the source statistics measured here equal `tables/reinhard_stats.csv` (largest difference {worst:.1e}), so the fixed photos differ from the stored "
           "ones only by the pixels left out;", "- the tissue of every fixed photo with its own statistics reaches its target.", ""]
    (QA / "report.md").write_text("\n".join(md))
    for k, d in paths.items():
        (d / "README.md").write_text(
            f"# {d.name}\n\n{SETS[k].capitalize()}, with the black-mark fix; built by `src/preprocessing/training_data/build_stain_sets.py` on {time.strftime('%Y-%m-%d')} "
            f"(report: `../qa/stain_sets/report.md`).\n\n"
            f"- `images/train/`, `images/val/`: {len(st)} photos at 0.5 µm/px. {sum(1 - r['fixed'] for r in rows[k])} are links to the stored copies in "
            f"`{OLD['ihc'].name}` or `{OLD['he'].name}`; {sum(r['fixed'] for r in rows[k])} validation photos were computed again with the near-black pixels "
            "left out of their statistics.\n"
            "- `coco/`: links to the raw set's `train.json` and `val.json`, the ground truth of every image set.\n"
            "- `sources.csv`: for every photo its stain, the target it was mapped to and where its pixels come from.\n"
            "- No YOLO labels or lists: the set holds what the whole-photo models read.\n")
    print(f"written: {', '.join(str(p) for p in paths.values())}; fixed photos: {sorted(fixed)}; report {QA / 'report.md'}")


if __name__ == "__main__":
    main()
