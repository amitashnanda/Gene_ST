#!/usr/bin/env python
"""Step 3: Reinhard colour copies: P2 / P01 (IHC reference) and P3 / P02 (H&E reference).

Colour only: no second resize; labels, COCO and lists are copied unchanged (paths rewritten).
  * Glass region (smooth and pale at 4 µm/px) and white reference (the image's own glass colour): color.prepare,
    always on the 0.5 µm/px raw PNG.
  * Per-image statistics: lαβ mean/SD of each image's stained, non-glass pixels (tables/reinhard_stats.csv).
  * SOURCE statistics used for the transform one set per scanned slide or donor
    (color.stats_scope: UniToPatho slides, GTEx donors, BooleanLab pieces + raw_unique Sahoo crops), tissue pixels
    pooled over the slide's images (UniToPatho: split group = slide; GTEx: group = donor = one WSI; BooleanLab and
    raw_unique Sahoo crops: the slide number at the start of the file name, NOT the tissue-piece group, which spans
    ~11 serial sections stained separately); per image for everything else (camera photos, Soni and other crops,
    TMA cores).
  * IHC target: the reference image (paths.ihc_reference), same statistics rule.
  * H&E target: per-image statistics of the TRAINING H&E images, median per source (UniToPatho, GTEx, Dataverse H&E),
    averaged over the three sources.
    The training image closest to it is copied to references/reference_he.png for illustration only.
  * Every image (IHC and H&E) is mapped to the variant's target. Stained tissue gets the Reinhard transform; glass
    and near-white pixels (lumen, mucus) are white-balanced to neutral 240 (the padding colour);
    weight = (1 - feathered glass) x smoothstep in OD (color.reinhard_protected).
  * Native-resolution copies (P01, P02): the same source statistics and targets applied to the ORIGINAL pixels
    (genest.io.load_rgb), glass weight map resized from the 0.5 µm/px one, so the colour mapping equals P2 / P3 and
    only the geometry differs (color.reinhard_protected_tiled, row strips). Needs native_yolo (build_yolo_native.py) for labels/lists.
Usage (env spatial):  python src/preprocessing/training_data/normalize_reinhard.py [--reuse-stats] [--no-native] [--workers N]
  --workers N     processes (default: config 'workers'; about 2 GB of memory each at most)
  --reuse-stats   reuse tables/reinhard_stats.csv (statistics depend only on the raw images and the colour config)
  --no-native     only the 0.5 µm/px copies
Writes tables/reinhard_stats.csv, tables/reinhard_apply.csv (clipped fraction per variant), references/
{color_reference_ihc.png, reference_he.png, targets.json}, reinhard_{ihc,he}_0.5um/, reinhard_{ihc,he}_native/.
"""
import argparse
import csv
import json
import re
import shutil
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import color  # noqa: E402
from genest.config import Log, derived, load_config, write_json  # noqa: E402
from genest.io import load_rgb, png_rgb, save_png  # noqa: E402

CFG = load_config()
CC = CFG["color"]
VAR = CFG["variants"]
RAW = derived(CFG, VAR["raw"])
NATIVE = derived(CFG, VAR["native"])
OUT = {"ihc": derived(CFG, VAR["reinhard_ihc"]), "he": derived(CFG, VAR["reinhard_he"])}
OUT_NATIVE = {"ihc": derived(CFG, VAR["reinhard_ihc_native"]), "he": derived(CFG, VAR["reinhard_he_native"])}
TARGETS = {}
STAT_COLS = ["mu_l", "mu_a", "mu_b", "sd_l", "sd_a", "sd_b"]
SRC_COLS = ["src_" + c for c in STAT_COLS]


def stats_work(t):
    rgb = png_rgb(RAW / t["rel"])
    prep = color.prepare(rgb, CC)
    m, frac = color.stats_mask(prep, CC)
    n, s1, s2 = color.region_sums(color.rgb_to_lab(rgb), m)
    mu, sd = color.pooled_stats([(n, s1, s2)])
    return t["uid"], mu, sd, frac, prep["glass_fraction"], prep["ref"], n


def apply_work(t):
    rgb = png_rgb(RAW / t["rel"])
    prep = color.prepare(rgb, CC)
    lab = color.rgb_to_lab(rgb)
    lo, hi = CC["rolloff_od"]
    clips = {}
    for v, (mu, sd) in TARGETS.items():
        out, clips[v] = color.reinhard_protected(rgb, lab, t["mu"], t["sd"], mu, sd, prep, glass=CC["glass_target"],
                                                 od_lo=lo, od_hi=hi)
        save_png(OUT[v] / t["rel"], out)
    del lab
    if t.get("src"):
        nat = load_rgb(t["src"])
        assert nat.shape[:2] == (t["h"], t["w"]), (t["uid"], nat.shape, t["h"], t["w"])
        wg = cv2.resize(prep["wg"].astype(np.float32), (t["w"], t["h"]), interpolation=cv2.INTER_LINEAR)
        res = color.reinhard_protected_tiled(nat, t["mu"], t["sd"], TARGETS, prep["ref"], wg, glass=CC["glass_target"],
                                             od_lo=lo, od_hi=hi)
        for v, (out, c) in res.items():
            save_png(OUT_NATIVE[v] / "images" / t["split"] / f"{t['uid']}.png", out)
            clips[v + "_native"] = c
    return t["uid"], clips


def init(targets):
    TARGETS.update(targets)


def scope_key(row, man_row, sc):
    """Pooling key (one scanned slide) for the source statistics, or None for per-image statistics."""
    if row["set"] in sc["group_sets"]:
        return row["group"]                                    # UniToPatho slide; GTEx donor (one WSI per donor)
    if row["group"] in sc.get("svs_groups", []):
        m = re.match(r"(\d{7})", man_row["file_name"])        # <slide number>_x<x>_... or <slide number>.svs (1, ...)
        return f"svs_{m.group(1)}" if m else None
    return None


def write_native_meta(root, v, log):
    """Labels, COCO (file names -> .png), lists and data.yaml of a native Reinhard copy, from native_yolo."""
    shutil.copytree(NATIVE / "labels", root / "labels")
    (root / "coco").mkdir(parents=True, exist_ok=True)
    for f in sorted((NATIVE / "coco").glob("*.json")):
        J = json.loads(f.read_text())
        for im in J["images"]:
            im["file_name"] = str(Path(im["file_name"]).with_suffix(".png"))
        (root / "coco" / f.name).write_text(json.dumps(J))
    (root / "lists").mkdir(exist_ok=True)
    for lst in sorted((NATIVE / "lists").glob("*.txt")):
        lines = [str(root / Path(x).relative_to(NATIVE).with_suffix(".png")) for x in lst.read_text().split()]
        (root / "lists" / lst.name).write_text("\n".join(lines) + "\n")
    (root / "data.yaml").write_text((NATIVE / "data.yaml").read_text().replace(str(NATIVE), str(root))
                                    .replace("original images (symlinks), native resolution",
                                             f"Reinhard ({v}) copy of the original images, native resolution"))
    ref = "the old IHC color_reference.png" if v == "ihc" else "the averaged H&E training target"
    (root / "README.md").write_text(
        f"# {root.name}\n\nReinhard colour transfer of the ORIGINAL images (native resolution, as `native_yolo`) to "
        f"{ref}. Same source statistics (per slide/donor or per image, tables/reinhard_stats.csv) and targets "
        f"(references/targets.json) as `{OUT[v].name}`, so the colour mapping equals "
        f"{'P2' if v == 'ihc' else 'P3'}'s and only the geometry differs. Glass weight map resized from the 0.5 µm/px "
        f"one. Labels and COCO as `native_yolo` (PNG file names). Used by {'P01' if v == 'ihc' else 'P02'}.\n")
    log(f"[{root.name}] labels, COCO, lists, data.yaml written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse-stats", action="store_true")
    ap.add_argument("--no-native", action="store_true")
    ap.add_argument("--workers", type=int, default=int(CFG["workers"]))
    args = ap.parse_args()
    log = Log(CFG, "normalize_reinhard")
    outs = list(OUT.values()) + ([] if args.no_native else list(OUT_NATIVE.values()))
    for v in outs:
        if v.exists():
            raise SystemExit(f"{v} exists; remove it first (never overwrite silently)")
    if not args.no_native and not (NATIVE / "data.yaml").exists():
        raise SystemExit(f"{NATIVE} missing: run build_yolo_native.py first (native copies take labels and lists from it)")
    man = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "manifest.csv"), newline=""))}
    srow = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "split.csv"), newline=""))}
    split = {u: r["split"] for u, r in srow.items()}
    tasks = [dict(uid=u, rel=f"images/{split[u]}/{u}.png", split=split[u]) for u in sorted(man)]
    missing = [t["rel"] for t in tasks if not (RAW / t["rel"]).exists()]
    assert not missing, f"{len(missing)} raw images missing, e.g. {missing[:3]}"

    # 1) per-image statistics (stained, non-glass pixels), with pixel counts for pooling
    t0 = time.time()
    stats = {}
    stats_csv = derived(CFG, "tables", "reinhard_stats.csv")
    if args.reuse_stats:
        for r in csv.DictReader(open(stats_csv, newline="")):
            stats[r["uid"]] = (np.array([float(r[c]) for c in STAT_COLS[:3]]), np.array([float(r[c]) for c in STAT_COLS[3:]]),
                               float(r["stained_fraction"]), float(r["glass_fraction"]),
                               np.array([float(r[f"ref_{c}"]) for c in "rgb"]), int(r["n_px"]))
        assert set(stats) == set(man), "reinhard_stats.csv does not cover the manifest"
        log(f"reused statistics of {len(stats)} images from {stats_csv}")
    else:
        with Pool(args.workers) as pool:
            for i, (uid, mu, sd, frac, gfrac, ref, n) in enumerate(pool.imap_unordered(stats_work, tasks, chunksize=4), 1):
                stats[uid] = (mu, sd, frac, gfrac, ref, n)
                if i % 250 == 0 or i == len(tasks):
                    log(f"stats {i}/{len(tasks)}, {time.time() - t0:.0f} s")
    low = [u for u in stats if stats[u][2] < CC["min_tissue_fraction"]]
    log(f"stained fraction < {CC['min_tissue_fraction']}: {len(low)} images (statistics over all non-glass pixels) {low[:10]}")
    g = np.array([stats[u][3] for u in stats])
    log(f"glass fraction: median {np.median(g):.1%}, images with glass >= 1 %: {(g >= 0.01).sum()} of {len(g)}")

    # 2) source statistics: pooled per slide/donor where configured (exact pooling from n, mean, SD per image)
    sc = CC["stats_scope"]
    groups = defaultdict(list)
    for u in stats:
        k = scope_key(srow[u], man[u], sc)
        if k is not None:
            mu, sd, n = stats[u][0], stats[u][1], stats[u][5]
            groups[k].append((u, (n, n * mu, n * (sd * sd + mu * mu))))
    gstats = {k: color.pooled_stats([s for _, s in v]) for k, v in groups.items()}
    src = {}
    for u in stats:
        k = scope_key(srow[u], man[u], sc)
        src[u] = ("group", k, *gstats[k]) if k is not None else ("image", "", stats[u][0], stats[u][1])
    shift = np.array([abs(src[u][2][0] - stats[u][0][0]) for u in stats if src[u][0] == "group"])
    log(f"source statistics: {len(groups)} pooled groups covering {sum(len(v) for v in groups.values())} images "
        f"({', '.join(f'{k}: {len(v)}' for k, v in sorted(groups.items()))}); per image: "
        f"{sum(src[u][0] == 'image' for u in stats)}. |source l mean - image l mean| for pooled images: "
        f"median {np.median(shift):.3f}, max {shift.max():.3f}")
    with open(stats_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "set", "split", "stain", "domain", *STAT_COLS, "stained_fraction", "glass_fraction",
                    "ref_r", "ref_g", "ref_b", "n_px", "scope", "group", *SRC_COLS])
        for u in sorted(stats):
            mu, sd, frac, gfrac, ref, n = stats[u]
            scope, k, smu, ssd = src[u]
            w.writerow([u, man[u]["set"], split[u], man[u]["stain"], man[u]["domain"],
                        *[f"{x:.5f}" for x in (*mu, *sd)], f"{frac:.4f}", f"{gfrac:.4f}", *[f"{x:.1f}" for x in ref],
                        n, scope, k, *[f"{x:.6f}" for x in (*smu, *ssd)]])

    # 3) references (method unchanged)
    ref_dir = derived(CFG, "references")
    ref_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CFG["paths"]["ihc_reference"], ref_dir / "color_reference_ihc.png")
    _, ihc_mu, ihc_sd, ihc_frac, ihc_prep = color.region_stats(load_rgb(ref_dir / "color_reference_ihc.png"), CC)
    src_of = lambda u: {"UTP": "UTP", "GTX": "GTEX", "GT2": "GTEX", "DVS": "DVS_HE"}[man[u]["code"]]  # noqa: E731
    he_train = [u for u in stats if split[u] == "train" and man[u]["stain"] == "HE"]
    per_src = {}
    for s in CC["he_reference_sources"]:
        X = np.array([np.r_[stats[u][0], stats[u][1]] for u in he_train if src_of(u) == s])
        per_src[s] = {"n": len(X), "median": np.median(X, 0)}
    he_vec = np.mean([per_src[s]["median"] for s in per_src], 0)
    allX = np.array([np.r_[stats[u][0], stats[u][1]] for u in he_train])
    z = ((allX - he_vec) / allX.std(0)) ** 2
    medoid = he_train[int(np.argmin(z.sum(1)))]
    shutil.copy2(RAW / f"images/train/{medoid}.png", ref_dir / "reference_he.png")
    targets = {"ihc": (ihc_mu, ihc_sd), "he": (he_vec[:3], he_vec[3:])}
    write_json(ref_dir / "targets.json", {
        "space": "Ruderman lαβ on 0-255 RGB (HistomicsTK formulas)",
        "statistics": f"stained pixels (summed OD > {CC['tissue_od_threshold']} relative to the image's glass colour) "
                      "outside the glass region (color.prepare)",
        "source_statistics": "pooled per scanned slide for " + ", ".join(sc["group_sets"])
                             + " (group = slide / donor) and per SVS slide id for " + ", ".join(sc.get("svs_groups", []))
                             + "; per image otherwise (tables/reinhard_stats.csv src_*)",
        "protection": f"glass region and near-white pixels white-balanced to ({CC['glass_target']},)*3; Reinhard weight = "
                      f"(1 - feathered glass) x smoothstep(OD; {CC['rolloff_od'][0]}, {CC['rolloff_od'][1]})",
        "ihc": {"source": str(CFG["paths"]["ihc_reference"]), "mu": ihc_mu.tolist(), "sd": ihc_sd.tolist(),
                "stained_fraction": ihc_frac, "glass_fraction": ihc_prep["glass_fraction"]},
        "he": {"mu": he_vec[:3].tolist(), "sd": he_vec[3:].tolist(), "medoid_uid": medoid,
               "medoid_set": man[medoid]["set"], "medoid_file": man[medoid]["file_name"],
               "medoid_note": "illustration only: the target is the six numbers above, never this image",
               "per_source_median": {s: {"n": per_src[s]["n"], "mu": per_src[s]["median"][:3].tolist(),
                                         "sd": per_src[s]["median"][3:].tolist()} for s in per_src}}})
    log(f"IHC target mu {np.round(ihc_mu, 3)} sd {np.round(ihc_sd, 3)}")
    log(f"H&E target mu {np.round(he_vec[:3], 3)} sd {np.round(he_vec[3:], 3)}; medoid {medoid} ({man[medoid]['file_name']})")
    v1 = Path(CFG["paths"]["derived"]).parent / "references" / "targets.json"
    if v1.exists() and v1 != ref_dir / "targets.json":
        T1 = json.loads(v1.read_text())
        d = max(np.abs(np.r_[T1[k]["mu"], T1[k]["sd"]] - np.r_[targets[k][0], targets[k][1]]).max() for k in targets)
        log(f"targets against an earlier build ({v1}): max |difference| {d:.2e} (expected ~0: same images and method)")

    # 4) apply both targets: 0.5 µm/px copies and (unless --no-native) native-resolution copies
    raw_dir = Path(CFG["paths"]["raw"])
    work = []
    for t in tasks:
        u = t["uid"]
        w = dict(t, mu=src[u][2], sd=src[u][3])
        if not args.no_native:
            w.update(src=str(raw_dir / man[u]["set"] / "Images" / man[u]["file_name"]), w=int(man[u]["width"]),
                     h=int(man[u]["height"]))
        work.append(w)
    work.sort(key=lambda w: -(w.get("w", 0) * w.get("h", 0)))      # largest first: better load balance
    t0 = time.time()
    clips = {}
    with Pool(args.workers, initializer=init, initargs=(targets,)) as pool:
        for i, (uid, c) in enumerate(pool.imap_unordered(apply_work, work, chunksize=1), 1):
            clips[uid] = c
            if i % 100 == 0 or i == len(work):
                log(f"apply {i}/{len(work)}, {time.time() - t0:.0f} s")
    keys = list(OUT) + ([] if args.no_native else [v + "_native" for v in OUT_NATIVE])
    with open(derived(CFG, "tables", "reinhard_apply.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "set", "stain", *[f"clip_{k}" for k in keys]])
        for u in sorted(clips):
            w.writerow([u, man[u]["set"], man[u]["stain"], *[f"{clips[u][k]:.5f}" for k in keys]])
    for k in keys:
        c = np.array([clips[u][k] for u in clips])
        worst = max(clips, key=lambda u: clips[u][k])
        log(f"[{k}] tissue pixels clipped at 0/255: median {np.median(c):.3%}, p95 {np.percentile(c, 95):.3%}, "
            f"max {c.max():.3%} ({worst}, {man[worst]['set']})")

    # 5) labels, COCO, lists (paths rewritten), data.yaml, README
    for v, root in OUT.items():
        for sub in ("labels", "coco"):
            shutil.copytree(RAW / sub, root / sub)
        (root / "lists").mkdir(exist_ok=True)
        for lst in (RAW / "lists").glob("*.txt"):
            (root / "lists" / lst.name).write_text(lst.read_text().replace(str(RAW), str(root)))
        (root / "data.yaml").write_text((RAW / "data.yaml").read_text().replace(str(RAW), str(root)))
        ref = "the old IHC color_reference.png" if v == "ihc" else "the averaged H&E training target"
        (root / "README.md").write_text(
            f"# {root.name}\n\nReinhard colour transfer of `{RAW.name}` (same pixels and geometry) to {ref}.\n"
            f"Every image, IHC and H&E, is mapped to this one target. Source statistics: pooled per "
            f"scanned slide ({', '.join(sc['group_sets'])}: group; {', '.join(sc.get('svs_groups', []))}: SVS id), "
            f"per image otherwise "
            f"(tables/reinhard_stats.csv, columns src_*); targets in references/targets.json. Stained tissue gets the "
            f"Reinhard transform; glass (smooth and pale at 4 µm/px) and near-white pixels (lumen, mucus) are "
            f"white-balanced to neutral {CC['glass_target']} (the padding colour). Clipping per image in "
            f"tables/reinhard_apply.csv. Used by {'P2' if v == 'ihc' else 'P3'}.\n")
    if not args.no_native:
        for v, root in OUT_NATIVE.items():
            write_native_meta(root, v, log)
    log("done")


if __name__ == "__main__":
    main()
