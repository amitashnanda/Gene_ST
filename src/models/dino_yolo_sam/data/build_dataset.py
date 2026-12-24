#!/usr/bin/env python
"""Build the dino_yolo_sam datasets: old Reinhard (IHC reference) -> resize with glass padding -> lossless PNG.

  OMP_NUM_THREADS=1 python src/models/dino_yolo_sam/data/build_dataset.py [--workers 110] [--big-workers 20] [--only UID ...]
                                                          (env spatial; CPU only; about 2 min with 130 processes)
  Never more processes are started than this job has CPUs. MEMORY decides the rest: an image above 30 MP (182 of the
  2,009) needs about 6.5 GB while it is normalized, any other image up to 2.2 GB. On a shared node with 57 GB:
  --workers 10 --big-workers 3 (about 20 min).

Every image of tables/split.csv (make_split.py), one recipe for all of them:
1. read the original (genest.io.load_rgb: the frame the labels were drawn in; identical pixels to cv2.imread);
2. old Reinhard to the IHC reference at the original resolution (reinhard_old.py: HistomicsTK, whole-image statistics);
3. ONE scale factor so that the long side equals the canvas side (INTER_AREA to shrink, Lanczos to enlarge);
4. centred on a square canvas, the rest filled with the image's own glass colour (canvas.py);
5. PNG written by OpenCV (lossless). Polygons get the same scale and offset (labels of seg_train, seg_val, extval).

Output (<derived> = paths.derived of config.yaml: dataset/derived/v3/dino_yolo_sam):
  seg/images/{train,val}/<uid>.png   seg/labels/{train,val}/<uid>.txt     segmentation (all RUQ + NCI, half of BLB)
  ssl/images/<uid>.png                                                   DINOv3 pool (no labels)
  extval/images/<uid>.png            extval/labels/<uid>.txt             validation photos of the other sets
  lists/*.txt, data.yaml, data_<all validation photos>.yaml (v3: data_v3val245.yaml), references/, tables/build.csv,
  tables/build_info.json, README.md
Nothing outside <derived> is written.
"""
import argparse
import os
import resource
import shutil
import time
from collections import Counter
from multiprocessing import Pool
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))              # common, canvas, reinhard_old
import canvas as C  # noqa: E402
import reinhard_old as R
from common import (Log, cpu_budget, derived, image_path, label_path, load_config, native_label_path, original_path,
                    read_csv, sha256, val_all, write_csv, write_json, write_versions)
from genest.io import load_rgb

CFG = load_config()
G = {}
BIG_PX = 30e6                       # images above this get the small pool (HistomicsTK needs ~100 bytes per pixel)


def init(mu, sd, fallback):
    cv2.setNumThreads(1)
    G.update(mu=mu, sd=sd, fallback=fallback)


def work(t):
    t0 = time.time()
    cc, cv = CFG["color"], CFG["canvas"]
    order = cc["channel_order"]
    rgb = load_rgb(t["src"])
    h, w = rgb.shape[:2]
    if (w, h) != (int(t["width"]), int(t["height"])):
        raise ValueError(f"{t['uid']}: image is {w}x{h}, manifest says {t['width']}x{t['height']}")
    bgr = np.ascontiguousarray(rgb[..., ::-1])
    del rgb
    norm = R.normalize(bgr, G["mu"], G["sd"], order)
    clip_hi, clip_lo = float((norm == 255).any(2).mean()), float((norm == 0).any(2).mean())
    p = C.plan(w, h, cv["size"], cv["upscale"], cv["center"])
    small = C.resize(norm, p, cv["shrink_interp"], cv["enlarge_interp"])
    src_small = C.resize(bgr, p, cv["shrink_interp"], cv["enlarge_interp"])
    del norm, bgr
    color, fb = C.pad_color(small, G["fallback"], cv["pad"]["top_fraction"], cv["pad"]["min_channel"])
    out = C.to_canvas(small, p, color)
    dst = image_path(CFG, t["uid"], t["role"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.png")
    if not cv2.imwrite(str(tmp), out, [cv2.IMWRITE_PNG_COMPRESSION, int(cv["png_compression"])]):
        raise IOError(f"could not write {tmp}")
    os.replace(tmp, dst)
    n = Counter()
    if t["role"] != "ssl":
        lines = []
        for c, xy in C.read_yolo_polygons(t["label"]):
            lines.append(C.yolo_line(c, C.norm_to_canvas_norm(xy, p)))
            n[c] += 1
        lp = label_path(CFG, t["uid"], t["role"])
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("\n".join(lines) + ("\n" if lines else ""))
    smu, ssd = R.lab_stats(src_small, order)
    omu, osd = R.lab_stats(small, order)
    row = {"uid": t["uid"], "role": t["role"], "code": t["code"], "width": w, "height": h, "scale": f"{p['scale']:.6f}",
           "new_w": p["new_w"], "new_h": p["new_h"], "left": p["left"], "top": p["top"],
           "pad_r": int(color[2]), "pad_g": int(color[1]), "pad_b": int(color[0]), "pad_fallback": int(fb),
           "pad_fraction": f"{1 - p['new_w'] * p['new_h'] / p['size'] ** 2:.4f}",
           "clip_hi": f"{clip_hi:.5f}", "clip_lo": f"{clip_lo:.5f}", "n_crypt": n[0], "n_gland": n[1],
           "seconds": f"{time.time() - t0:.1f}",
           "peak_gb": f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f}"}
    for name, v in (("src_mu", smu), ("src_sd", ssd), ("out_mu", omu), ("out_sd", osd)):
        for i, ch in enumerate("lab"):
            row[f"{name}_{ch}"] = f"{v[i]:.5f}"
    return row


def prune(rows, log):
    """Remove images, labels and label caches that do not belong to the current split (e.g. after the split changed)."""
    keep = {(r["role"], r["uid"]) for r in rows}
    removed = 0
    for role in ("seg_train", "seg_val", "ssl", "extval"):
        for d, ext in ((image_path(CFG, "x", role).parent, ".png"), (label_path(CFG, "x", role).parent, ".txt")):
            if d.is_dir():
                for f in d.iterdir():
                    if f.is_file() and f.suffix == ext and (role, f.stem) not in keep:
                        f.unlink()
                        removed += 1
    caches = [c for d in (derived(CFG, "seg", "labels"), derived(CFG, "extval")) if d.is_dir() for c in d.glob("*.cache")]
    for c in caches:
        c.unlink()
    log(f"pruned {removed} files of an earlier split and {len(caches)} label caches (rebuild them with build_label_cache.py)")


def write_lists(rows, log):
    d = derived(CFG, "lists")
    d.mkdir(parents=True, exist_ok=True)
    by = {ro: sorted(str(image_path(CFG, r["uid"], ro)) for r in rows if r["role"] == ro)
          for ro in ("seg_train", "seg_val", "ssl", "extval")}
    lists = {"seg_train": by["seg_train"], "seg_val": by["seg_val"], "extval": by["extval"],
             val_all(CFG): sorted(by["seg_val"] + by["extval"]), "ssl_strict": by["ssl"],
             "ssl_all": sorted(by["ssl"] + by["extval"])}
    if len(lists[val_all(CFG)]) != int(CFG["protocol"]["val_images"]):
        raise SystemExit(f"list {val_all(CFG)} would hold {len(lists[val_all(CFG)])} images, the protocol has "
                         f"{CFG['protocol']['val_images']} validation photos")
    for name, files in lists.items():
        (d / f"{name}.txt").write_text("\n".join(files) + "\n")
    names = {0: "Crypt", 1: "Gland"}
    root = derived(CFG)
    for fname, val in (("data.yaml", "seg_val"), (f"data_{val_all(CFG)}.yaml", val_all(CFG))):
        (root / fname).write_text(
            "# dino_yolo_sam: Ultralytics data file (labels: .../labels/... next to .../images/...)\n"
            + yaml.safe_dump({"path": str(root), "train": "lists/seg_train.txt", "val": f"lists/{val}.txt",
                              "names": names}, sort_keys=False))
    log("lists: " + ", ".join(f"{k} {len(v)}" for k, v in lists.items()))
    return {k: len(v) for k, v in lists.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=110, help="processes for ordinary images")
    ap.add_argument("--big-workers", type=int, default=20, help="processes for images above 30 MP")
    ap.add_argument("--only", nargs="*", help="build only these uids (test; lists and tables are not rewritten)")
    a = ap.parse_args()
    budget = cpu_budget(a.workers + a.big_workers)                 # both pools work at the same time
    a.big_workers = max(1, min(a.big_workers, budget // 4 if budget < a.workers + a.big_workers else a.big_workers))
    a.workers = max(1, min(a.workers, budget - a.big_workers))
    log = Log(derived(CFG, "logs", "build_dataset.log"))
    t0 = time.time()
    order = CFG["color"]["channel_order"]
    mu, sd = R.reference_stats(CFG["paths"]["reference"], order)
    ref = cv2.imread(CFG["paths"]["reference"])
    fallback = C.glass_color(ref, CFG["canvas"]["pad"]["top_fraction"])
    log(f"reference {CFG['paths']['reference']} ({ref.shape[1]}x{ref.shape[0]}), channel order {order}: mu "
        f"{np.round(mu, 5).tolist()} sd {np.round(sd, 5).tolist()}; its glass colour (R, G, B) "
        f"{fallback[::-1].tolist()} is the padding fallback")
    rd = derived(CFG, "references")
    rd.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CFG["paths"]["reference"], rd / "color_reference.png")
    write_json(rd / "reference_stats.json", {
        "source": CFG["paths"]["reference"], "sha256": sha256(CFG["paths"]["reference"]), "channel_order": order,
        "mu": mu.tolist(), "sd": sd.tolist(), "glass_rgb": fallback[::-1].tolist(),
        "computed_as": "htk.preprocessing.color_conversion.lab_mean_std(cv2.imread(reference))"})

    split = read_csv(derived(CFG, "tables", "split.csv"))
    if a.only:
        split = [r for r in split if r["uid"] in set(a.only)]
    tasks = []
    for r in split:
        t = {k: r[k] for k in ("uid", "role", "code", "width", "height")}
        t["src"] = str(original_path(CFG, r["uid"], r["protocol_split"]))
        t["label"] = str(native_label_path(CFG, r["uid"], r["protocol_split"]))
        tasks.append(t)
    px = lambda t: int(t["width"]) * int(t["height"])  # noqa: E731
    big = sorted((t for t in tasks if px(t) > BIG_PX), key=px, reverse=True)
    small = sorted((t for t in tasks if px(t) <= BIG_PX), key=px, reverse=True)
    log(f"{len(tasks)} images: {len(big)} above 30 MP ({a.big_workers} processes), {len(small)} others "
        f"({a.workers} processes)")
    rows = []
    with Pool(a.big_workers, initializer=init, initargs=(mu, sd, fallback)) as pb, \
            Pool(a.workers, initializer=init, initargs=(mu, sd, fallback)) as ps:
        jobs = [pb.imap_unordered(work, big), ps.imap_unordered(work, small, chunksize=4)]
        for name, it, n in (("ordinary", jobs[1], len(small)), ("large", jobs[0], len(big))):
            for i, row in enumerate(it, 1):
                rows.append(row)
                if i % 200 == 0 or i == n:
                    log(f"  {name}: {i}/{n} done ({time.time() - t0:.0f} s)")
    rows.sort(key=lambda r: r["uid"])
    if a.only:
        for r in rows:
            log(str({k: r[k] for k in ("uid", "role", "width", "height", "scale", "new_w", "new_h", "left", "top",
                                       "pad_r", "pad_g", "pad_b", "pad_fallback", "clip_hi", "n_crypt", "n_gland",
                                       "seconds", "peak_gb")}))
        return
    write_csv(derived(CFG, "tables", "build.csv"), rows)
    prune(rows, log)
    counts = write_lists(rows, log)
    info = {"built": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0), "version": CFG["version"],
            "protocol": dict(CFG["protocol"]),
            "images": len(rows), "roles": dict(Counter(r["role"] for r in rows)), "lists": counts,
            "reference_sha256": sha256(CFG["paths"]["reference"]), "reference_mu": mu.tolist(),
            "reference_sd": sd.tolist(), "color": CFG["color"], "canvas": CFG["canvas"],
            "pad_fallback_images": sum(int(r["pad_fallback"]) for r in rows),
            "objects": {"crypt": sum(int(r["n_crypt"]) for r in rows), "gland": sum(int(r["n_gland"]) for r in rows)}}
    write_json(derived(CFG, "tables", "build_info.json"), info)
    write_versions(derived(CFG, "tables", "build_versions.txt"), modules=("numpy", "cv2", "histomicstk", "PIL"))
    (derived(CFG) / "README.md").write_text(
        f"# dino_yolo_sam datasets, version {CFG['version']}\n\nBuilt by `src/models/dino_yolo_sam/data/make_split.py --write` and "
        f"`build_dataset.py` ({info['built']}).\n\n"
        f"- Validation = the {CFG['protocol']['val_images']} validation photos of data protocol {CFG['protocol']['name']} "
        f"(`lists/{val_all(CFG)}.txt` = `seg_val` + `extval`); none of them is in `seg_train` or in `ssl_strict`.\n"
        "- Every image: Reinhard to the IHC reference (HistomicsTK, whole-image statistics), "
        f"then one scale factor (long side -> {CFG['canvas']['size']} px), centred on a "
        f"{CFG['canvas']['size']}x{CFG['canvas']['size']} canvas padded with the image's own glass colour; lossless PNG. "
        "No cropping, no stretching, no µm/px resampling.\n"
        "- `seg/`: segmentation data: all of RUQ and NCI, half of BLB (`images/`, `labels/`, each with `train/` and "
        "`val/`).\n"
        "- `ssl/images/`: DINOv3 pool (the other half of BLB, and GTEX, GTEX-2, unitopath, Dataverse). `extval/`: the "
        "validation photos of those other sets; they are part of the pool list `ssl_all`, and their labels "
        "are kept for evaluation only.\n"
        f"- `lists/`: seg_train, seg_val, extval, {val_all(CFG)} (= seg_val + extval), ssl_all (= ssl + extval), ssl_strict.\n"
        f"- `data.yaml` (val = seg_val), `data_{val_all(CFG)}.yaml` (val = all {CFG['protocol']['val_images']} validation photos).\n"
        "- `tables/`: split.csv, split_report.md, build.csv (geometry and colour of every image), size_study.md; "
        "`qa/`: report and sheets; `references/`: the reference image and its statistics.\n")
    log(f"done: {len(rows)} images in {time.time() - t0:.0f} s; padding fallback used for "
        f"{info['pad_fallback_images']} images -> {derived(CFG)}")


if __name__ == "__main__":
    main()
