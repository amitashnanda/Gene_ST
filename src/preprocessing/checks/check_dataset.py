#!/usr/bin/env python
"""Step 3b: QA of the derived datasets. Exit code 1 if any check fails.

Checks: counts per split vs split.csv; image headers (8-bit RGB PNG, size = scale table) for every variant;
COCO geometry (points inside, area = polygon area > 0, bbox = extent); YOLO labels = COCO; identical labels across
variants; rasterized alignment of original vs scaled polygons; Reinhard outputs hit their targets; ORB near-duplicate
audit across the train/val boundary (raw_unique). Writes qa/qa_report.md, overlays and Reinhard example panels.
Also: the split (forced training groups, validation per domain, no group on both sides);
native-resolution Reinhard copies (P01/P02: size = original, labels = native_yolo, formula, neutral glass, tissue
statistics vs the 0.5 µm/px copy); glass-mask audit sheets (qa/glass_audit/); clipping by source (qa/clipping_by_source.md).
Usage (env spatial):  python src/preprocessing/checks/check_dataset.py
"""
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import coco, color, match, scale  # noqa: E402
from genest.config import Log, derived, load_config  # noqa: E402
from genest.io import load_rgb, png_rgb  # noqa: E402

CFG = load_config()
QA = CFG["qa"]
VARIANTS = {k: derived(CFG, CFG["variants"][k]) for k in ("raw", "reinhard_ihc", "reinhard_he")}      # 0.5 µm/px copies
NATIVE = derived(CFG, CFG["variants"]["native"])
NATIVE_RH = {k: derived(CFG, CFG["variants"][f"reinhard_{k}_native"]) for k in ("ihc", "he")}
OUTDIR = derived(CFG, "qa")
COLORS = {1: (230, 30, 30), 2: (30, 170, 30)}          # Crypt red, Gland green (RGB)


def raster(p, h, w):
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.round(np.asarray(p) * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
    return m


def camera_uids(man, split):
    return [u for u in sorted(split) if man[u]["code"] == "NCI" or man[u]["subset"].startswith("icc50")]


def tg_all():
    return json.loads(derived(CFG, "references", "targets.json").read_text())


def shrink(img, max_side):
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def main():
    log = Log(CFG, "check_dataset")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(QA["seed"])
    man = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "manifest.csv"), newline=""))}
    split = {r["uid"]: r["split"] for r in csv.DictReader(open(derived(CFG, "tables", "split.csv"), newline=""))}
    st = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "scale_table.csv"), newline=""))}
    srow = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "split.csv"), newline=""))}
    results = []                                         # (check, PASS/FAIL, detail)

    def check(name, ok, detail=""):
        results.append((name, "PASS" if ok else "FAIL", detail))
        log(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    # 0) split: forced training groups, no group on both sides, validation per domain
    forced = CFG["split"].get("force_train_groups") or {}
    pool_of = {"NCI": "NCI", "GTX": "GTEX", "GT2": "GTEX", "UTP": "UTP", "DVS": "DVS", "RUQ": "RUQ", "BLB": "BLB"}
    bad_forced = [u for u, r in srow.items() if r["split"] == "val"
                  and r["group"] in forced.get(pool_of[man[u]["code"]], [])]
    check("split: forced training groups are in training", not bad_forced,
          f"{forced}; still in val: {bad_forced[:3]}")
    sides = defaultdict(set)
    for u, r in srow.items():
        sides[(pool_of[man[u]["code"]], r["group"])].add(r["split"])
    both = [g for g, s in sides.items() if len(s) > 1]
    check("split: no group on both sides", not both, f"{both[:5]}")
    dom = Counter((r["domain"], r["split"]) for r in srow.values())
    ngr = {d: len({(pool_of[man[u]["code"]], r["group"]) for u, r in srow.items() if r["split"] == "val" and r["domain"] == d})
           for d in ("he_ileum", "he_colon", "ihc")}
    check("split: validation per domain (images, groups)", all(dom[(d, "val")] > 0 for d in ngr),
          ", ".join(f"{d} {dom[(d, 'val')]} images / {ngr[d]} groups" for d in ngr)
          + f"; train {sum(v for (d, s), v in dom.items() if s == 'train')}, val {sum(v for (d, s), v in dom.items() if s == 'val')}")

    # 1) files and headers, every variant
    for v, root in VARIANTS.items():
        bad, n = [], Counter()
        for uid, s in split.items():
            p = root / "images" / s / f"{uid}.png"
            n[s] += 1
            try:
                with Image.open(p) as im:
                    if im.format != "PNG" or im.mode != "RGB" or im.size != (int(st[uid]["w2"]), int(st[uid]["h2"])):
                        bad.append(f"{uid}:{im.format}/{im.mode}/{im.size}")
            except FileNotFoundError:
                bad.append(f"{uid}: missing")
        extra = [p.name for s in ("train", "val") for p in (root / "images" / s).glob("*.png") if p.stem not in split]
        check(f"[{v}] images present, 8-bit RGB PNG, size = scale table", not bad and not extra,
              f"{dict(n)}; problems {len(bad)} {bad[:3]}; extra {extra[:3]}")
        for lst, expect in (("train.txt", n["train"]), ("val.txt", n["val"])):
            lines = (root / "lists" / lst).read_text().split()
            check(f"[{v}] lists/{lst} entries exist", len(lines) == expect and all(Path(x).exists() for x in lines),
                  f"{len(lines)} lines")

    # 2) COCO geometry + YOLO (raw), identical labels across variants
    raw = VARIANTS["raw"]
    tot, geo_bad = Counter(), []
    cocos = {}
    for s in ("train", "val"):
        J = json.loads((raw / "coco" / f"{s}.json").read_text())
        cocos[s] = J
        ims = {i["id"]: i for i in J["images"]}
        per_img = defaultdict(list)
        for a in J["annotations"]:
            im = ims[a["image_id"]]
            p = np.asarray(a["segmentation"][0]).reshape(-1, 2)
            tot[(s, a["category_id"])] += 1
            per_img[a["image_id"]].append(a)
            ar = scale.polygon_area(p)
            bb = scale.bbox_xywh(p)
            if (p.min() < 0 or (p[:, 0] > im["width"]).any() or (p[:, 1] > im["height"]).any() or ar <= 0
                    or abs(ar - a["area"]) > 1e-2 * max(1, ar) or max(abs(x - y) for x, y in zip(bb, a["bbox"])) > 1e-2):
                geo_bad.append(f"{im['extra']['uid']}#{a['id']}")
        ybad = []
        for iid, im in ims.items():
            lines = (raw / "labels" / s / f"{im['extra']['uid']}.txt").read_text().split("\n")
            lines = [x for x in lines if x.strip()]
            cls = Counter(int(x.split()[0]) for x in lines)
            vals = np.array([float(t) for x in lines for t in x.split()[1:]])
            want = Counter(a["category_id"] - 1 for a in per_img[iid])
            if cls != want or vals.min() < 0 or vals.max() > 1:
                ybad.append(im["extra"]["uid"])
        check(f"[raw] YOLO labels match COCO ({s})", not ybad, f"mismatches {len(ybad)} {ybad[:3]}")
    n_c = tot[("train", 1)] + tot[("val", 1)]
    n_g = tot[("train", 2)] + tot[("val", 2)]
    n_i = len(cocos["train"]["images"]) + len(cocos["val"]["images"])
    check("totals as in the manifest (images / Crypt / Gland)", (n_i, n_c, n_g) == (len(man), sum(int(r["n_crypt"]) for r in man.values()), sum(int(r["n_gland"]) for r in man.values())), f"{n_i} / {n_c} / {n_g}")
    check("COCO geometry: points inside, area = polygon area > 0, bbox = extent", not geo_bad,
          f"problems {len(geo_bad)} {geo_bad[:5]}")
    for v, root in VARIANTS.items():
        if v == "raw":
            continue
        same = all(hashlib.sha256((root / "coco" / f).read_bytes()).digest() ==
                   hashlib.sha256((raw / "coco" / f).read_bytes()).digest() for f in
                   ("train.json", "val.json", "val_he_ileum.json", "val_he_colon.json", "val_ihc.json"))
        same &= all((root / "labels" / s / f"{u}.txt").read_bytes() == (raw / "labels" / s / f"{u}.txt").read_bytes()
                    for u, s in split.items())
        check(f"[{v}] COCO and labels identical to raw", same)

    # 3) rasterized alignment: original polygon at native size, resized like the image, vs scaled polygon
    src = {}
    for folder in CFG["sets"]:
        _, anns, _ = coco.load_source(Path(CFG["paths"]["raw"]) / folder / "_annotations.coco.json")
        for lst in anns.values():
            for a in lst:
                src[(folder, a["id"])] = a["segmentation"][0]
    by_set = defaultdict(list)
    for s in ("train", "val"):
        ims = {i["id"]: i for i in cocos[s]["images"]}
        for a in cocos[s]["annotations"]:
            by_set[ims[a["image_id"]]["extra"]["set"]].append((ims[a["image_id"]], a))
    align_rows, align_bad = [], []
    for folder, items in sorted(by_set.items()):
        for k in rng.choice(len(items), size=min(QA["align_instances_per_set"], len(items)), replace=False):
            im, a = items[k]
            ex = im["extra"]
            w, h, w2, h2 = ex["orig_width"], ex["orig_height"], im["width"], im["height"]
            m0 = raster(np.asarray(src[(folder, a["extra"]["src_ann_id"])]).reshape(-1, 2), h, w).astype(np.float32)
            if (w2, h2) != (w, h):
                m0 = cv2.resize(m0, (w2, h2), interpolation=cv2.INTER_AREA if w2 < w else cv2.INTER_LINEAR)
            m0 = m0 > 0.5
            m1 = raster(np.asarray(a["segmentation"][0]).reshape(-1, 2), h2, w2) > 0
            iou = (m0 & m1).sum() / max(1, (m0 | m1).sum())
            thr = QA["align_iou_min_small"] if a["area"] < QA["small_area_px"] else QA["align_iou_min"]
            align_rows.append(iou)
            if iou < thr:
                align_bad.append(f"{ex['uid']}#{a['id']} IoU {iou:.3f} (area {a['area']:.0f})")
    check(f"alignment IoU, {QA['align_instances_per_set']} instances per set", not align_bad,
          f"n {len(align_rows)}, min {min(align_rows):.4f}, median {np.median(align_rows):.4f}; below threshold {align_bad[:5]}")

    # 4) Reinhard copies, 30 random images per variant (camera photos always included: dim, tinted glass):
    #    (a) fully weighted tissue pixels equal the Reinhard formula (to rounding); (b) glass-region pixels are neutral
    #    grey, not tinted; (c) clipping of fully transformed pixels at 0/255, over all images (reinhard_apply.csv).
    tg = json.loads(derived(CFG, "references", "targets.json").read_text())
    cc = CFG["color"]
    lo, hi = cc["rolloff_od"]
    rst = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "reinhard_stats.csv"), newline=""))}
    rap = {r["uid"]: r for r in csv.DictReader(open(derived(CFG, "tables", "reinhard_apply.csv"), newline=""))}
    uids = sorted(split)
    camera = [u for u in uids if man[u]["code"] == "NCI" or man[u]["subset"].startswith("icc50")]
    sample = list(rng.choice(uids, size=min(24, len(uids)), replace=False)) + list(rng.choice(camera, size=min(6, len(camera)), replace=False))
    for v, key in (("reinhard_ihc", "ihc"), ("reinhard_he", "he")):
        mu_t, sd_t = np.array(tg[key]["mu"]), np.array(tg[key]["sd"])
        errs, tints, levels = [], [], []
        for u in sample:
            rgb = png_rgb(raw / "images" / split[u] / f"{u}.png")
            prep = color.prepare(rgb, cc)
            w = (1.0 - prep["wg"]) * color.stain_weight(prep["od"], lo, hi)
            out = png_rgb(VARIANTS[v] / "images" / split[u] / f"{u}.png")
            sk = "src_" if "src_mu_l" in rst[u] else ""          # the source statistics actually used
            mu_s = np.array([float(rst[u][sk + c]) for c in ("mu_l", "mu_a", "mu_b")])
            sd_s = np.array([float(rst[u][sk + c]) for c in ("sd_l", "sd_a", "sd_b")])
            inner = w >= 0.999
            exp = color.lab_to_rgb((color.rgb_to_lab(rgb[inner]) - mu_s) / sd_s * sd_t + mu_t)
            ok = ((exp >= 0) & (exp <= 255)).all(-1)
            errs.append(float(np.median(np.abs(out[inner][ok].astype(np.float64) - exp[ok]).max(-1))))
            glass = prep["wg"] > 0.999
            if glass.mean() > 0.01:
                med = np.median(out[glass], 0).astype(np.float64)
                tints.append(float(med.max() - med.min()))
                levels.append(float(med.mean()))
        check(f"[{v}] tissue pixels (full weight) = Reinhard formula ({len(sample)} images)", max(errs) <= 1.0,
              f"median |error| per image: max {max(errs):.2f} grey levels")
        check(f"[{v}] glass region is neutral: channel spread of its median <= 6", max(tints) <= 6,
              f"{len(tints)} images with >= 1 % glass; spread median {np.median(tints):.1f}, max {max(tints):.1f}; "
              f"level median {np.median(levels):.0f}, min {min(levels):.0f} (target {cc['glass_target']})")
        clip = np.array([float(rap[u][f"clip_{key}"]) for u in uids])
        worst = uids[int(np.argmax(clip))]
        check(f"[{v}] tissue pixels clipped at 0/255 (all images)", np.median(clip) < 0.01 and clip.max() < 0.15,
              f"median {np.median(clip):.3%}, p95 {np.percentile(clip, 95):.3%}, max {clip.max():.3%} ({worst})")

    # 4b) native-resolution Reinhard copies (P01/P02), when built
    if all(r.exists() for r in NATIVE_RH.values()):
        nat_coco = {f.name: json.loads(f.read_text()) for f in (NATIVE / "coco").glob("*.json")}
        for key, root in NATIVE_RH.items():
            bad = []
            for u, s in split.items():
                p = root / "images" / s / f"{u}.png"
                try:
                    with Image.open(p) as im:
                        if im.format != "PNG" or im.mode != "RGB" or im.size != (int(man[u]["width"]), int(man[u]["height"])):
                            bad.append(f"{u}:{im.format}/{im.mode}/{im.size}")
                except FileNotFoundError:
                    bad.append(f"{u}: missing")
            check(f"[reinhard_{key}_native] images present, 8-bit RGB PNG, size = original", not bad,
                  f"problems {len(bad)} {bad[:3]}")
            lab_same = all((root / "labels" / s / f"{u}.txt").read_bytes() == (NATIVE / "labels" / s / f"{u}.txt").read_bytes()
                           for u, s in split.items())
            coco_same = True
            for name, J0 in nat_coco.items():
                J = json.loads((root / "coco" / name).read_text())
                coco_same &= J["annotations"] == J0["annotations"] and [Path(i["file_name"]).stem for i in J["images"]] == \
                    [Path(i["file_name"]).stem for i in J0["images"]]
            lists_ok = all(len((root / "lists" / n).read_text().split()) == len((NATIVE / "lists" / n).read_text().split())
                           and all(Path(x).exists() for x in (root / "lists" / n).read_text().split())
                           for n in ("train.txt", "train_he2x.txt", "val.txt"))
            check(f"[reinhard_{key}_native] labels and COCO identical to native_yolo; lists complete",
                  lab_same and coco_same and lists_ok, f"labels {lab_same}, coco {coco_same}, lists {lists_ok}")
        # formula, neutral glass, and tissue statistics vs the 0.5 µm/px copy, on a sample incl. the largest images
        big = sorted(split, key=lambda u: -int(man[u]["width"]) * int(man[u]["height"]))[:3]
        nsample = list(dict.fromkeys(big + list(rng.choice(sorted(split), size=min(7, len(split)), replace=False))
                                     + list(rng.choice(c := camera_uids(man, split), size=min(2, len(c)), replace=False))))
        for key in ("ihc", "he"):
            mu_t, sd_t = np.array(tg_all()[key]["mu"]), np.array(tg_all()[key]["sd"])
            errs, tints, dl = [], [], []
            for u in nsample:
                r05 = png_rgb(raw / "images" / split[u] / f"{u}.png")
                prep = color.prepare(r05, cc)
                nat = load_rgb(Path(CFG["paths"]["raw"]) / man[u]["set"] / "Images" / man[u]["file_name"])
                H, W = nat.shape[:2]
                wg = cv2.resize(prep["wg"].astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                out = png_rgb(NATIVE_RH[key] / "images" / split[u] / f"{u}.png")
                mu_s = np.array([float(rst[u]["src_" + c]) for c in ("mu_l", "mu_a", "mu_b")])
                sd_s = np.array([float(rst[u]["src_" + c]) for c in ("sd_l", "sd_a", "sd_b")])
                sub = (slice(0, H, max(1, H // 1500)), slice(0, W, max(1, W // 1500)))     # every k-th pixel: memory
                x, o, wgs = nat[sub], out[sub], wg[sub]
                w = (1.0 - wgs) * color.stain_weight(color.od_sum(x, prep["ref"]), lo, hi)
                inner = w >= 0.999
                exp = color.lab_to_rgb((color.rgb_to_lab(x[inner]) - mu_s) / sd_s * sd_t + mu_t)
                ok = ((exp >= 0) & (exp <= 255)).all(-1)
                errs.append(float(np.median(np.abs(o[inner][ok].astype(np.float64) - exp[ok]).max(-1))))
                gl = wgs > 0.999
                if gl.mean() > 0.01:
                    med = np.median(o[gl], 0).astype(np.float64)
                    tints.append(float(med.max() - med.min()))
                o05 = png_rgb(VARIANTS[f"reinhard_{key}"] / "images" / split[u] / f"{u}.png")
                m05 = prep["stained"]
                l05 = color.rgb_to_lab(o05[m05])[:, 0].mean() if m05.any() else np.nan
                lnat = color.rgb_to_lab(o[inner])[:, 0].mean() if inner.any() else np.nan
                dl.append(abs(float(lnat - l05)))
            check(f"[reinhard_{key}_native] tissue pixels (full weight) = Reinhard formula ({len(nsample)} images incl. "
                  f"the 3 largest)", max(errs) <= 1.0, f"median |error| per image: max {max(errs):.2f} grey levels")
            check(f"[reinhard_{key}_native] glass region is neutral (channel spread <= 6)", not tints or max(tints) <= 6,
                  f"{len(tints)} images with >= 1 % glass; max spread {max(tints) if tints else 0:.1f}")
            check(f"[reinhard_{key}_native] tissue l mean vs the 0.5 µm/px copy: |difference| <= 0.05",
                  np.nanmax(dl) <= 0.05, f"median {np.nanmedian(dl):.3f}, max {np.nanmax(dl):.3f} (resolution effect in log space)")
    else:
        check("native Reinhard copies (P01/P02) built", False, "missing: run normalize_reinhard.py without --no-native")

    # 4c) clipping by source and stain (all images), and glass-mask audit sheets (visual review)
    keys = [k[5:] for k in next(iter(rap.values())) if k.startswith("clip_")]
    md_c = ["# Clipping at 0/255 of fully transformed tissue pixels, by source and stain", "",
            "| set | stain | n | " + " | ".join(f"{k} median / p95 / max" for k in keys) + " |",
            "|---|---|---|" + "---|" * len(keys)]
    for folder in CFG["sets"]:
        for stn in ("IHC", "HE"):
            us = [u for u in uids if man[u]["set"] == folder and man[u]["stain"] == stn]
            if not us:
                continue
            cells = []
            for k in keys:
                c = np.array([float(rap[u][f"clip_{k}"]) for u in us])
                cells.append(f"{np.median(c):.2%} / {np.percentile(c, 95):.2%} / {c.max():.2%}")
            md_c.append(f"| {folder} | {stn} | {len(us)} | " + " | ".join(cells) + " |")
    (OUTDIR / "clipping_by_source.md").write_text("\n".join(md_c) + "\n")
    check("clipping by source written (qa/clipping_by_source.md)", True, f"{len(md_c) - 4} rows")
    ga = OUTDIR / "glass_audit"
    ga.mkdir(exist_ok=True)
    n_audit = 0
    for folder in CFG["sets"]:
        us = [u for u in uids if man[u]["set"] == folder]
        for u in rng.choice(us, size=min(8, len(us)), replace=False):
            r05 = png_rgb(raw / "images" / split[u] / f"{u}.png")
            prep = color.prepare(r05, cc)
            ov_ = r05.astype(np.float32).copy()
            ov_[prep["wg"] > 0.5] = 0.55 * ov_[prep["wg"] > 0.5] + 0.45 * np.array([60, 120, 255], np.float32)
            ov_ = ov_.astype(np.uint8)
            cnts, _ = cv2.findContours(prep["stained"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov_, cnts, -1, (255, 60, 60), 2)
            panels = []
            for name, img in (("raw", r05), ("glass (blue) / stained (red)", ov_),
                              ("P2 IHC", png_rgb(VARIANTS["reinhard_ihc"] / "images" / split[u] / f"{u}.png")),
                              ("P3 H&E", png_rgb(VARIANTS["reinhard_he"] / "images" / split[u] / f"{u}.png"))):
                s = 420 / img.shape[0]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                img = cv2.copyMakeBorder(img, 34, 0, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(img, name, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
                panels.append(img)
            cv2.imwrite(str(ga / f"{folder}_{u}.jpg"), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            n_audit += 1
    check("glass-mask audit sheets written (qa/glass_audit/, review by eye)", n_audit == sum(min(8, sum(man[u]["set"] == f for u in uids)) for f in CFG["sets"]), f"{n_audit} images")

    # 5) ORB near-duplicate audit: raw_unique training images vs raw_unique validation (Soni crops)
    ruq = [u for u in uids if man[u]["code"] == "RUQ"]
    val_u = [u for u in ruq if split[u] == "val"]
    tr_u = [u for u in ruq if split[u] == "train" and man[u]["subset"] in ("other", "icc50_hd", "icc50_soni", "im12")]
    feats = {u: match.features(png_rgb(raw / "images" / split[u] / f"{u}.png")) for u in val_u + tr_u}
    dup = [(a, b, n) for a in tr_u for b in val_u if (n := match.overlap_inliers(feats[a], feats[b])) >= match.OVERLAP_INLIERS]
    check(f"ORB audit: {len(tr_u)} raw_unique training images vs {len(val_u)} validation crops, no shared field", not dup,
          f"pairs >= {match.OVERLAP_INLIERS} inliers: {dup[:5]}")

    # 6) visual panels
    ov = OUTDIR / "overlays"
    ov.mkdir(exist_ok=True)
    for folder, items in sorted(by_set.items()):
        ims = sorted({im["extra"]["uid"]: im for im, _ in items}.values(), key=lambda i: i["extra"]["uid"])
        for k in rng.choice(len(ims), size=min(QA["overlays_per_set"], len(ims)), replace=False):
            im = ims[k]
            u = im["extra"]["uid"]
            rgb = png_rgb(raw / im["file_name"]).copy()
            for s2 in ("train", "val"):
                for a in cocos[s2]["annotations"]:
                    if cocos[s2]["images"][a["image_id"] - 1]["extra"]["uid"] == u:
                        p = np.round(np.asarray(a["segmentation"][0]).reshape(-1, 2) * 16).astype(np.int32)
                        cv2.polylines(rgb, [p], True, COLORS[a["category_id"]], 3, cv2.LINE_AA, shift=4)
            cv2.imwrite(str(ov / f"{folder}_{u}.jpg"), cv2.cvtColor(shrink(rgb, 1600), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
    rx = OUTDIR / "reinhard_examples"
    rx.mkdir(exist_ok=True)
    for folder in CFG["sets"]:
        us = [u for u in uids if man[u]["set"] == folder]
        for u in rng.choice(us, size=min(QA["reinhard_examples_per_set"], len(us)), replace=False):
            panels = []
            for v in ("raw", "reinhard_ihc", "reinhard_he"):
                img = png_rgb(VARIANTS[v] / "images" / split[u] / f"{u}.png")
                s = 600 / img.shape[0]
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                img = cv2.copyMakeBorder(img, 40, 0, 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(img, v, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
                panels.append(img)
            cv2.imwrite(str(rx / f"{folder}_{u}.jpg"), cv2.cvtColor(np.hstack(panels), cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])

    md = ["# QA report: derived datasets", "", f"Variants: {', '.join(f'`{p.name}`' for p in VARIANTS.values())}. "
          "Overlays (Crypt red, Gland green) in `qa/overlays/`; Reinhard panels (raw | IHC ref | H&E ref) in "
          "`qa/reinhard_examples/`.", "", "| check | result | detail |", "|---|---|---|"]
    md += [f"| {c} | {r} | {d.replace('|', '/')} |" for c, r, d in results]
    (OUTDIR / "qa_report.md").write_text("\n".join(md) + "\n")
    n_fail = sum(r == "FAIL" for _, r, _ in results)
    log(f"QA: {len(results) - n_fail} PASS, {n_fail} FAIL -> {OUTDIR / 'qa_report.md'}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
