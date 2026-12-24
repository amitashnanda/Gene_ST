#!/usr/bin/env python
"""QA of the dino_yolo_sam datasets (after make_split.py and build_dataset.py).

  OMP_NUM_THREADS=1 python src/models/dino_yolo_sam/data/check_dataset.py [--workers 120] [--no-orb]     (env spatial; CPU only; about
                                4 min with 120 processes; never more processes than this job has CPUs)

Checks (PASS / FAIL in <derived>/qa/report.md):
 1. every image has exactly one role; halves and validation groups as designed; lists match the roles;
 2. every canvas is size x size x 3; everything outside the image region equals the recorded padding colour;
 3. labels: polygon counts equal the curated counts; all points inside the image region; mapping a canvas polygon back
    to the original reproduces the curated polygon; the polygon drawn on the canvas matches the original mask resized
    by the same recipe (IoU);
 4. colour: the first version's own normalized Visium tiles are reproduced byte for byte; normalized statistics vs the
    reference; clipping and padding colours by stain;
 5. no near-duplicate (ORB, >= split.orb_min_inliers inliers) between a validation image and any other image.
Also writes contact sheets (qa/sheets/) and qa/qa.json.
"""
import argparse
import json
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))              # common, canvas, reinhard_old
import canvas as C  # noqa: E402
import reinhard_old as R
from common import (Log, cpu_budget, derived, image_path, label_path, load_config, md_table, native_label_path,
                    read_csv, val_all, write_json)
from genest import match
from genest.io import load_rgb

CFG = load_config()
SIZE = int(CFG["canvas"]["size"])
LABELLED = ("seg_train", "seg_val", "extval")
COLORS = {0: (0, 230, 255), 1: (255, 255, 0)}              # BGR: crypt yellow, gland cyan
FEAT = {}


def plan_of(b):
    return {"w": int(b["width"]), "h": int(b["height"]), "size": SIZE, "scale": float(b["scale"]),
            "new_w": int(b["new_w"]), "new_h": int(b["new_h"]), "left": int(b["left"]), "top": int(b["top"]),
            "sx": int(b["new_w"]) / int(b["width"]), "sy": int(b["new_h"]) / int(b["height"])}


def check_image(t):
    """Geometry, padding and label checks of one image -> dict of measurements."""
    b, role = t["build"], t["build"]["role"]
    p = plan_of(b)
    out = {"uid": b["uid"], "role": role, "code": b["code"]}
    img = cv2.imread(str(image_path(CFG, b["uid"], role)), cv2.IMREAD_UNCHANGED)
    out["shape_ok"] = img is not None and img.shape == (SIZE, SIZE, 3) and img.dtype == np.uint8
    if not out["shape_ok"]:
        return out
    x1, y1, x2, y2 = C.image_region(p)
    pad = np.ones((SIZE, SIZE), bool)
    pad[y1:y2, x1:x2] = False
    color = np.array([int(b["pad_b"]), int(b["pad_g"]), int(b["pad_r"])], np.uint8)
    out["pad_ok"] = bool((img[pad] == color).all()) if pad.any() else True
    q = C.plan(p["w"], p["h"], SIZE, CFG["canvas"]["upscale"], CFG["canvas"]["center"])
    out["plan_ok"] = (all(p[k] == q[k] for k in ("new_w", "new_h", "left", "top")) and abs(p["scale"] - q["scale"]) < 1e-6
                      and max(p["new_w"], p["new_h"]) == SIZE)
    if role not in LABELLED:
        return out
    cur = C.read_yolo_polygons(t["native_label"])
    new = C.read_yolo_polygons(label_path(CFG, b["uid"], role))
    out["n_curated"], out["n_new"] = len(cur), len(new)
    out["counts_ok"] = (len(cur) == len(new) and [c for c, _ in cur] == [c for c, _ in new]
                        and len(cur) == int(t["n_crypt"]) + int(t["n_gland"]))
    inside, back, ious, sizes = True, 0.0, [], []
    need_mask = t["iou"]
    for (c, a), (_, n) in zip(cur, new):
        px = n * SIZE                                              # canvas pixels
        inside &= bool((px[:, 0] >= x1 - 1).all() and (px[:, 0] <= x2 + 1).all()
                       and (px[:, 1] >= y1 - 1).all() and (px[:, 1] <= y2 + 1).all())
        orig = a * np.array([p["w"], p["h"]])
        back = max(back, float(np.abs(C.canvas_to_original(px, p) - orig).max()))
        sizes.append(float(np.sqrt(C.polygon_area(px))))
        if need_mask:
            bx1, by1 = np.floor(orig.min(0)).astype(int) - 2
            bx2, by2 = np.ceil(orig.max(0)).astype(int) + 3
            bx1, by1, bx2, by2 = max(bx1, 0), max(by1, 0), min(bx2, p["w"]), min(by2, p["h"])
            if bx2 - bx1 < 2 or by2 - by1 < 2:
                continue
            m = np.zeros((by2 - by1, bx2 - bx1), np.uint8)
            cv2.fillPoly(m, [np.round(orig - [bx1, by1]).astype(np.int32)], 1)
            # the box resized exactly as the image is (same factors), then placed on the canvas
            cx1, cy1 = int(np.floor(bx1 * p["sx"])), int(np.floor(by1 * p["sy"]))
            cx2, cy2 = int(np.ceil(bx2 * p["sx"])), int(np.ceil(by2 * p["sy"]))
            if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                continue
            M = np.array([[p["sx"], 0, bx1 * p["sx"] - cx1], [0, p["sy"], by1 * p["sy"] - cy1]], np.float64)
            ref = cv2.warpAffine(m.astype(np.float32), M, (cx2 - cx1, cy2 - cy1), flags=cv2.INTER_AREA
                                 if p["scale"] < 1 else cv2.INTER_LINEAR) > 0.5
            got = np.zeros((cy2 - cy1, cx2 - cx1), np.uint8)
            cv2.fillPoly(got, [np.round(px - [x1 + cx1, y1 + cy1]).astype(np.int32)], 1)
            got = got.astype(bool)
            union = (ref | got).sum()
            if union >= 100:
                ious.append(float((ref & got).sum() / union))
    out.update(inside_ok=inside, back_err=back, ious=ious, sizes=sizes)
    return out


def feat_of(t):
    uid, role = t
    g = cv2.imread(str(image_path(CFG, uid, role)), cv2.IMREAD_GRAYSCALE)
    return uid, {"plain": match.orb_feats(g), "mirror": match.orb_feats(cv2.flip(g, 1))}


def init_pairs(feats):
    FEAT.update(feats)
    cv2.setNumThreads(1)


def pair_chunk(pairs):
    return [(a, b, match.overlap_inliers(FEAT[a], FEAT[b])) for a, b in pairs]


def confirm(pair):
    """Second look at a pair the shared matcher flagged. genest.match counts RANSAC inliers of a similarity transform
    and does not reject a COLLAPSED one (scale ~ 0: many points of one image mapped onto a single point of the other,
    which happens with dark debris). A real overlap needs a sane scale and >= threshold DISTINCT points in both images."""
    a, ra, b, rb, thr = pair
    ga = cv2.imread(str(image_path(CFG, a, ra)), cv2.IMREAD_GRAYSCALE)
    gb0 = cv2.imread(str(image_path(CFG, b, rb)), cv2.IMREAD_GRAYSCALE)
    best = {"scale": 0.0, "distinct": 0}
    for gb in (gb0, cv2.flip(gb0, 1)):
        (ka, da), (kb, db) = match.orb_feats(ga), match.orb_feats(gb)
        if da is None or db is None or len(da) < 20 or len(db) < 20:
            continue
        good = [m for m, n in (x for x in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2) if len(x) == 2)
                if m.distance < 0.75 * n.distance]
        if len(good) < 15:
            continue
        A, B = ka[[m.queryIdx for m in good]], kb[[m.trainIdx for m in good]]
        M, inl = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if M is None:
            continue
        inl = inl.ravel().astype(bool)
        distinct = min(len({tuple(np.round(x).astype(int)) for x in A[inl]}),
                       len({tuple(np.round(x).astype(int)) for x in B[inl]}))
        if distinct > best["distinct"]:
            best = {"scale": float(np.hypot(M[0, 0], M[1, 0])), "distinct": distinct}
    return a, b, best["distinct"] >= thr and 0.25 <= best["scale"] <= 4.0, best


def sheet(rows, path, n=12, cell=384):
    """Contact sheet of up to n canvases with their polygons."""
    rows = rows[:n]
    cols = 4
    grid = np.full((cell * int(np.ceil(len(rows) / cols)), cell * cols, 3), 255, np.uint8)
    for i, b in enumerate(rows):
        img = cv2.imread(str(image_path(CFG, b["uid"], b["role"])))
        if b["role"] in LABELLED:
            for c, xy in C.read_yolo_polygons(label_path(CFG, b["uid"], b["role"])):
                cv2.polylines(img, [np.round(xy * SIZE).astype(np.int32)], True, COLORS[c], 3)
        im = cv2.resize(img, (cell, cell), interpolation=cv2.INTER_AREA)
        cv2.putText(im, b["uid"], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        cv2.putText(im, b["uid"], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        grid[(i // cols) * cell:(i // cols + 1) * cell, (i % cols) * cell:(i % cols + 1) * cell] = im
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=120)
    ap.add_argument("--no-orb", action="store_true")
    a = ap.parse_args()
    a.workers = cpu_budget(a.workers)
    qa = derived(CFG, "qa")
    qa.mkdir(parents=True, exist_ok=True)
    log = Log(derived(CFG, "logs", "check_dataset.log"))
    t0 = time.time()
    split = {r["uid"]: r for r in read_csv(derived(CFG, "tables", "split.csv"))}
    build = {r["uid"]: r for r in read_csv(derived(CFG, "tables", "build.csv"))}
    checks, facts = [], {}

    def check(name, ok, detail):
        checks.append({"check": name, "result": "PASS" if ok else "**FAIL**", "detail": detail})
        log(f"{'PASS' if ok else 'FAIL'}: {name}: {detail}")

    # ---- 1. roles, halves, lists
    roles = Counter(r["role"] for r in split.values())
    check("every image has one role and was built", set(split) == set(build)
          and all(split[u]["role"] == build[u]["role"] for u in split), f"{len(split)} images, roles {dict(roles)}")
    sp = CFG["split"]
    for code in sp["half_sets"]:
        rs = [r for r in split.values() if r["code"] == code]
        seg = sum(r["role"] in ("seg_train", "seg_val") for r in rs)
        check(f"{code}: half for segmentation", abs(seg - len(rs) / 2) <= 0.5 and not any(r["role"] == "extval" for r in rs),
              f"{seg} of {len(rs)} images in the segmentation half, {len(rs) - seg} in the DINOv3 pool")
    for code in sp.get("full_seg_sets", []):
        rs = [r for r in split.values() if r["code"] == code]
        check(f"{code}: all images for segmentation", all(r["role"] in ("seg_train", "seg_val") for r in rs),
              f"{sum(r['role'] == 'seg_train' for r in rs)} train + {sum(r['role'] == 'seg_val' for r in rs)} validation "
              f"of {len(rs)} images, none in the DINOv3 pool")
    valg = {(c, g) for c, gs in sp["val_groups"].items() for g in gs}
    bad = [r["uid"] for r in split.values() if ((r["code"], r["group"]) in valg) != (r["role"] == "seg_val")]
    check("validation = whole tissue groups", not bad, f"groups {sorted(valg)}; images of these groups elsewhere, or "
          f"other images in seg_val: {len(bad)}")
    other = [r for r in split.values() if r["code"] not in sp["half_sets"] and r["code"] not in sp.get("full_seg_sets", [])]
    check("other sets: all images in the DINOv3 pool (list ssl_all)", all(r["role"] in ("ssl", "extval") for r in other)
          and all((r["role"] == "extval") == (r["protocol_split"] == "val") for r in other),
          f"{sum(r['role'] == 'ssl' for r in other)} pool images, {sum(r['role'] == 'extval' for r in other)} "
          "validation photos of the protocol kept apart as extval")
    pval = {u for u, r in split.items() if r["protocol_split"] == "val"}
    n_val, proto = int(CFG["protocol"]["val_images"]), CFG["protocol"]["name"]
    check(f"seg_val + extval = the {n_val} validation photos of protocol {proto}",
          pval == {u for u, r in split.items() if r["role"] in ("seg_val", "extval")} and len(pval) == n_val, f"{len(pval)} images")
    inside = [u for u in pval if split[u]["role"] in ("seg_train", "ssl")]
    check(f"no validation photo of protocol {proto} in segmentation training or in the pool list ssl_strict", not inside,
          f"{len(inside)} of {len(pval)} validation photos have the role seg_train or ssl")
    want = {"seg_train": {"seg_train"}, "seg_val": {"seg_val"}, "extval": {"extval"}, val_all(CFG): {"seg_val", "extval"},
            "ssl_strict": {"ssl"}, "ssl_all": {"ssl", "extval"}}
    ok, det = True, []
    for name, rs in want.items():
        files = derived(CFG, "lists", f"{name}.txt").read_text().split()
        exp = sorted(str(image_path(CFG, u, r["role"])) for u, r in split.items() if r["role"] in rs)
        ok &= sorted(files) == exp and all(Path(f).is_file() for f in files)
        det.append(f"{name} {len(files)}")
    check("lists match the roles and every listed file exists", ok, ", ".join(det))

    # ---- 2 + 3. geometry, padding, labels
    tasks = []
    for u, b in build.items():
        s = split[u]
        tasks.append({"build": b, "native_label": str(native_label_path(CFG, u, s["protocol_split"])),
                      "n_crypt": s["n_crypt"], "n_gland": s["n_gland"], "iou": b["role"] in LABELLED})
    with Pool(a.workers) as pool:
        res = pool.map(check_image, tasks, chunksize=8)
    check("canvas size", all(r["shape_ok"] for r in res), f"{sum(r['shape_ok'] for r in res)}/{len(res)} are {SIZE}x{SIZE}x3 uint8")
    check("geometry recorded = geometry recomputed", all(r.get("plan_ok") for r in res), f"{sum(bool(r.get('plan_ok')) for r in res)}/{len(res)}")
    check("padding is one colour (the recorded glass colour)", all(r.get("pad_ok") for r in res),
          f"{sum(bool(r.get('pad_ok')) for r in res)}/{len(res)} images; fallback colour used for "
          f"{sum(int(b['pad_fallback']) for b in build.values())}")
    lab = [r for r in res if r["role"] in LABELLED]
    n_obj = sum(r["n_new"] for r in lab)
    check("polygon counts = curated counts", all(r["counts_ok"] for r in lab), f"{len(lab)} labelled images, {n_obj} polygons "
          f"({sum(int(b['n_crypt']) for b in build.values())} crypts, {sum(int(b['n_gland']) for b in build.values())} glands)")
    check("all polygon points inside the image region", all(r["inside_ok"] for r in lab), f"{sum(r['inside_ok'] for r in lab)}/{len(lab)} images")
    back = max(r["back_err"] for r in lab)
    check("canvas polygon mapped back = curated polygon", back < 0.05, f"largest difference {back:.4f} original pixels")
    ious = np.array([v for r in lab for v in r["ious"]])
    check("polygon on the canvas = original mask resized by the same recipe", float(np.percentile(ious, 1)) >= 0.95,
          f"IoU over {len(ious)} objects: min {ious.min():.3f}, 1st percentile {np.percentile(ious, 1):.3f}, median {np.median(ious):.3f}")
    facts["object_size_px"] = {ro: [round(float(np.percentile([v for r in lab if r["role"] == ro for v in r["sizes"]], q)), 1)
                                    for q in (5, 50, 95)] for ro in LABELLED}

    # ---- 4. colour
    tiles = Path(CFG["paths"]["root"]) / "dataset/reference_tiles/A1_Patches_nm"        # tiles normalized by the first version
    raw = Path(CFG["paths"]["root"]) / "dataset/inference_dataset/small_intestine/old_patches/old_patches_A1"
    mu, sd = R.reference_stats(CFG["paths"]["reference"], CFG["color"]["channel_order"])
    same, total = 0, 0
    for f in sorted(tiles.glob("patch_*.png")) if tiles.is_dir() else []:
        if (raw / f.name).is_file():
            old = cv2.imread(str(f))
            new = R.normalize(np.ascontiguousarray(load_rgb(raw / f.name)[..., ::-1]), mu, sd, CFG["color"]["channel_order"])
            total += 1
            same += int(old.shape == new.shape and bool((old == new).all()))
    check("first version's normalized Visium tiles reproduced byte for byte", total > 0 and same == total,
          f"{same}/{total} tiles of dataset/reference_tiles identical")
    rows = []
    for stain in ("IHC", "HE"):
        bs = [b for u, b in build.items() if split[u]["stain"] == stain]
        g = lambda k: np.array([float(b[k]) for b in bs])  # noqa: E731
        dmu = np.max(np.abs(np.stack([g(f"out_mu_{c}") - mu[i] for i, c in enumerate("lab")])), axis=0)
        rows.append({"stain": stain, "images": len(bs),
                     "source l mean (median)": f"{np.median(g('src_mu_l')):.2f}", "normalized l mean (median)": f"{np.median(g('out_mu_l')):.2f}",
                     "max |mean - reference| (median / p95)": f"{np.median(dmu):.3f} / {np.percentile(dmu, 95):.3f}",
                     "pixels clipped at 255 (median / p95)": f"{np.median(g('clip_hi')):.1%} / {np.percentile(g('clip_hi'), 95):.1%}",
                     "padding colour R, G, B (median)": ", ".join(str(int(np.median(g(k)))) for k in ("pad_r", "pad_g", "pad_b")),
                     "padded part of the canvas (median)": f"{np.median(g('pad_fraction')):.0%}"})
    facts["colour"] = rows
    dall = np.array([max(abs(float(b[f"out_mu_{c}"]) - mu[i]) for i, c in enumerate("lab")) for b in build.values()])
    check("normalized statistics close to the reference", float(np.percentile(dall, 95)) < 0.15,
          f"max |mean - reference| over l, a, b: median {np.median(dall):.3f}, 95th percentile {np.percentile(dall, 95):.3f}, "
          f"max {dall.max():.3f} (measured on the resized 8-bit image; clipping and rounding move it)")

    # ---- 5. near-duplicates: validation images vs every other image
    if not a.no_orb:
        with Pool(a.workers) as pool:
            feats = dict(pool.map(feat_of, [(u, b["role"]) for u, b in build.items()], chunksize=8))
        val = sorted(u for u, r in split.items() if r["role"] in ("seg_val", "extval"))
        rest = sorted(u for u, r in split.items() if r["role"] in ("seg_train", "ssl"))
        pairs = [(v, o) for v in val for o in rest]
        chunks = [pairs[i:i + 400] for i in range(0, len(pairs), 400)]
        with Pool(a.workers, initializer=init_pairs, initargs=(feats,)) as pool:
            out = [x for ch in pool.imap_unordered(pair_chunk, chunks) for x in ch]
        thr = int(sp["orb_min_inliers"])
        flagged = sorted([x for x in out if x[2] >= thr], key=lambda x: -x[2])
        with Pool(min(a.workers, max(1, len(flagged)))) as pool:
            conf = {(va, ob): (ok, best) for va, ob, ok, best in
                    pool.map(confirm, [(x[0], split[x[0]]["role"], x[1], split[x[1]]["role"], thr) for x in flagged])} if flagged else {}
        real = [x for x in flagged if conf[(x[0], x[1])][0]]
        for role, title in (("seg_val", "seg_val and seg_train / DINOv3 pool"),
                            ("extval", "extval and seg_train / pool list ssl_strict")):
            fl = [x for x in flagged if split[x[0]]["role"] == role]
            rl = [x for x in real if split[x[0]]["role"] == role]
            check(f"no near-duplicate between {title}", not rl,
                  f"{sum(split[v]['role'] == role for v in val)} x {len(rest)} pairs; shared matcher flagged {len(fl)} "
                  f"(>= {thr} inliers), confirmed {len(rl)}" + (f"; the {len(fl)} flagged pairs are collapsed transforms "
                  "(scale ~ 0, all points mapped onto one), not shared tissue" if fl and not rl else ""))
        facts["orb_flagged"] = [{"val": x[0], "other": x[1], "inliers": x[2], "other_role": split[x[1]]["role"],
                                 "confirmed": conf[(x[0], x[1])][0], "scale": round(conf[(x[0], x[1])][1]["scale"], 4),
                                 "distinct_points": conf[(x[0], x[1])][1]["distinct"]} for x in flagged[:50]]

    # ---- sheets
    by = defaultdict(list)
    for u in sorted(build):
        by[(build[u]["role"], build[u]["code"])].append(build[u])
    rng = np.random.default_rng(0)
    for (role, code), bs in sorted(by.items()):
        pick = [bs[i] for i in sorted(rng.choice(len(bs), size=min(12, len(bs)), replace=False))]
        sheet(pick, qa / "sheets" / f"{role}_{code}.jpg")
    log(f"contact sheets: {qa / 'sheets'} ({len(by)} files)")

    n_fail = sum(c["result"] != "PASS" for c in checks)
    md = [f"# dino_yolo_sam dataset QA, version {CFG['version']} (check_dataset.py)\n", f"{time.strftime('%Y-%m-%d %H:%M:%S')}; **{len(checks) - n_fail} of "
          f"{len(checks)} checks PASS**.\n", md_table(checks, ["check", "result", "detail"]), "",
          "## Colour by stain (all images are normalized to the IHC reference as in the first version)\n",
          md_table(rows, list(rows[0].keys())), "",
          f"Reference (B, G, R order): mean {np.round(mu, 4).tolist()}, SD {np.round(sd, 4).tolist()}.\n",
          "## Object size on the canvas (sqrt of polygon area, px: 5th / 50th / 95th percentile)\n",
          md_table([{"role": k, "p5": v[0], "median": v[1], "p95": v[2]} for k, v in facts["object_size_px"].items()],
                   ["role", "p5", "median", "p95"]), "",
          "Contact sheets with the polygons drawn (crypt yellow, gland cyan): `qa/sheets/<role>_<set>.jpg`.\n"]
    (qa / "report.md").write_text("\n".join(md) + "\n")
    write_json(qa / "qa.json", {"checks": checks, "facts": facts, "seconds": round(time.time() - t0)})
    log(f"QA: {len(checks) - n_fail}/{len(checks)} PASS in {time.time() - t0:.0f} s -> {qa / 'report.md'}")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
