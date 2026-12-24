#!/usr/bin/env python
"""Test 1: how much do the six ensemble members lose on H&E validation photos that are made to look like Visium?
Inference only (GPU), no training, nothing written into dataset/. The annotation of the photos stays the same, so AP can be scored.

  cd Gene_ST; <env spatial python> src/models/ensemble/robustness.py [--prepare-only | --score-only <results folder>]

Photos: the 83 H&E validation photos (41 ileum, 42 colon; 0.5 um/px, raw RGB, the input of all six models). Conditions:
  clean         the photo as it is (control: does this path give the official scores?)
  colour_si     Reinhard (project's glass-protected version) to the tissue colour of the small-intestine Visium slide A1 (pooled over its patches)
  colour_li     the same to the large-intestine Visium slide A1
  blur_li       reduced to 1.195 um/px and enlarged again (bicubic), as the large-intestine patches are
  colour_blur_li  both
Writes results/ensemble/v3/analysis/robustness_<stamp>/: summary.md, scores.csv, run_config.yaml, STATUS, run.log, predictions/<condition>/<member>.json.
The modified photos are temporary files in --work.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble")]
import fuse as F                                                              # noqa: E402
import views as V                                                             # noqa: E402
from genest import color, scale                                               # noqa: E402
from genest import evaluation as ge                                           # noqa: E402
from genest.config import load_config                                         # noqa: E402
from genest.io import load_rgb, save_png                                      # noqa: E402
from genest.runs import RunLog, code_fingerprint, now, set_status, sha256, stamp, write_versions   # noqa: E402

CFG = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())
MEM, CORE = CFG["members"], CFG["core"]
SPY, YPY = "/path/to/envs/spatial/bin/python", "/path/to/envs/bench_yolo26/bin/python"
DC = load_config(ROOT / "src/configs/config_v3.yaml")
CC, SC = DC["color"], DC["scale"]
VISIUM = {"si": ("small_intestine/final_patches/A1", 0.5), "li": ("large_intestine/old_patches_A1", 1.195)}
CONDS = ["clean", "colour_si", "colour_li", "blur_li", "colour_blur_li"]
DOMS = ("he_ileum", "he_colon")


def half_um(rgb, um):
    h, w = rgb.shape[:2]
    w2, h2, _, _, method = scale.plan_resize(w, h, um, SC["target_um_per_px"], SC["keep_tolerance"])
    return scale.resample(rgb, w2, h2, method, enlarge=SC["enlarge_interpolation"])


def visium_target(folder, um):
    sums = []
    for p in sorted((ROOT / "dataset/inference_dataset" / folder).glob("*.png")):
        rgb = half_um(load_rgb(p), um)
        prep = color.prepare(rgb, CC)
        m, _ = color.stats_mask(prep, CC)
        sums.append(color.region_sums(color.rgb_to_lab(rgb), m))
    return color.pooled_stats(sums)


def to_visium_colour(rgb, target):
    lab, mu, sd, frac, prep = color.region_stats(rgb, CC)
    lo, hi = CC["rolloff_od"]
    out, clip = color.reinhard_protected(rgb, lab, mu, sd, target[0], target[1], prep, glass=CC["glass_target"], od_lo=lo, od_hi=hi)
    return out


def blur(rgb, um=1.195):
    h, w = rgb.shape[:2]
    f = 0.5 / um
    small = cv2.resize(rgb, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _init(tgt, work):
    G["tgt"], G["work"] = tgt, work
    cv2.setNumThreads(1)


def one_photo(im):
    rgb = load_rgb(ROOT / "dataset/derived/v3/raw_0.5um" / im["file_name"])
    tgt, work = G["tgt"], G["work"]
    imgs = {"clean": rgb, "colour_si": to_visium_colour(rgb, tgt["si"]), "colour_li": to_visium_colour(rgb, tgt["li"]), "blur_li": blur(rgb)}
    imgs["colour_blur_li"] = blur(imgs["colour_li"])
    for c in CONDS:
        save_png(work / c / f"{im['extra']['uid']}.png", imgs[c])
    return im["id"]


G = {}


def target_of(a):
    return a[0], visium_target(*a[1])


def prepare(work, log):
    gt = ge.load_gt(ROOT / CFG["paths"]["val_json"])
    ims = [i for i in gt.dataset["images"] if i["extra"]["domain"] in DOMS]
    ctx = get_context("fork")
    with ctx.Pool(2) as pool:
        tgt = dict(pool.map(target_of, list(VISIUM.items())))
    log("Visium tissue colour targets (lab mean / sd): " + "; ".join(f"{k} mu {np.round(v[0], 3).tolist()} sd {np.round(v[1], 3).tolist()}" for k, v in tgt.items()))
    for c in CONDS:
        (work / c).mkdir(parents=True, exist_ok=True)
    with ctx.Pool(40, initializer=_init, initargs=(tgt, work)) as pool:
        ids = pool.map(one_photo, ims, chunksize=1)
    log(f"{len(ims)} photos x {len(CONDS)} conditions written to {work}")
    return ids, tgt


def run_jobs(work, out, log):
    dirs = [f"{c}={work / c}" for c in CONDS]
    env0 = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="src:src/models", OMP_NUM_THREADS="4")
    spatial = lambda m: [SPY, "src/models/ensemble/predict_views.py", "--member", m, "--mode", "dir", "--dirs", *dirs, "--out", str(out / "predictions")]
    yolo = ["bash", "-c", f"exec {YPY} src/models/ensemble/predict_views_yolo.py --dirs {' '.join(dirs)} --out {out / 'predictions'}"]
    queues = {0: [("hibou_l", spatial("hibou_l"))], 1: [("uni", spatial("uni"))], 2: [("uni2_h", spatial("uni2_h"))], 3: [("swin_t", spatial("swin_t")), ("maskrcnn", spatial("maskrcnn")), ("yolo_p00", yolo)]}
    bad = []

    def worker(gpu):
        for name, cmd in queues[gpu]:
            t0 = time.time()
            with open(out / f"{name}.log", "w") as fh:
                rc = subprocess.run(cmd, cwd=ROOT, env=dict(env0, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=fh, stderr=subprocess.STDOUT).returncode
            log(f"{name} on GPU {gpu}: exit {rc}, {time.time() - t0:.0f} s")
            if rc:
                bad.append(name)
    ts = [threading.Thread(target=worker, args=(g,)) for g in queues]
    [t.start() for t in ts]
    [t.join() for t in ts]
    if bad:
        raise RuntimeError(f"failed: {bad} (see the logs in {out})")


def per_photo(gt, dets, ids, thr):
    """Tables for AP, and found / wrong at the given thresholds, per domain."""
    g_by = {i: F.gt_rles(gt.loadAnns(gt.getAnnIds(imgIds=[i])), gt.imgs[i]["height"], gt.imgs[i]["width"]) for i in ids}
    by = {}
    for d in dets:
        by.setdefault(d["image_id"], []).append(d)
    per, cnt = {}, {}
    for i in ids:
        for c in F.CATS:
            q = sorted((x for x in by.get(i, []) if x["category_id"] == c), key=lambda x: -x["score"])
            m = F.match(F.iou_matrix([F.enc(x["segmentation"]) for x in q], g_by[i][c]))
            s = np.array([x["score"] for x in q])
            per[(c, i)] = (s, m, len(g_by[i][c]))
            keep = s >= thr[c]
            cnt[(c, i)] = (int(m[0][keep].sum()), int((~m[0][keep]).sum()), len(g_by[i][c]))
    return per, cnt


def score_photo(i):
    gt, P, c = G["gt"], G["P"], G["cond"]
    H, W = gt.imgs[i]["height"], gt.imgs[i]["width"]
    g = F.gt_rles(gt.loadAnns(gt.getAnnIds(imgIds=[i])), H, W)
    per, cnt = {}, {}

    def add(name, dets, thr):
        per[name], cnt[name] = {}, {}
        for cl in F.CATS:
            q = sorted((x for x in dets if x["category_id"] == cl), key=lambda x: -x["score"])
            m = F.match(F.iou_matrix([F.enc(x["segmentation"]) for x in q], g[cl]))
            s = np.array([x["score"] for x in q])
            per[name][(cl, i)] = (s, m, len(g[cl]))
            keep = s >= thr[cl]
            cnt[name][(cl, i)] = (int(m[0][keep].sum()) if len(s) else 0, int((~m[0][keep]).sum()) if len(s) else 0, len(g[cl]))
    for m in CORE:
        add(m, [x for x in P[(c, m)] if x["image_id"] == i], G["thr"][m])
    for name, mem, e_thr in (("six_plain", CORE, {1: 0.8, 2: 0.85}), ("four_transformers_plain", CFG["transformers"], {1: 0.9, 2: 0.9})):      # validated thresholds of the ensembles
        ph = F.build(H, W, {k: [x for x in P[(c, m)] if x["image_id"] == i] for k, m in enumerate(mem)})
        res = F.as_coco(i, F.fuse(ph, list(range(len(mem))), ph.s.copy()))
        add(name, res, e_thr)
    return per, cnt


def score(out, log):
    gt = ge.load_gt(ROOT / CFG["paths"]["val_json"])
    ids = {d: [i for i in sorted(gt.getImgIds()) if gt.imgs[i]["extra"]["domain"] == d] for d in DOMS}
    ids["he"] = ids["he_ileum"] + ids["he_colon"]
    dom = {"he_ileum": ids["he_ileum"], "he_colon": ids["he_colon"]}
    thr = {m: {1: float(t["Crypt"]), 2: float(t["Gland"])} for m, t in ((m, json.loads((ROOT / MEM[m]["run"] / MEM[m]["eval"] / MEM[m]["weights"]["averaged"] / "metrics.json").read_text())["best_f1_threshold"]) for m in CORE)}
    P = {(c, m): json.loads((out / "predictions" / c / f"{m}.json").read_text()) for c in CONDS for m in CORE}
    rows, tabs = [], {}

    def add(name, cond, per, cnt, kind):
        tabs[(name, cond)] = per
        ap = {}
        for d in DOMS:
            for c in F.CATS:
                ap[(d, c)] = float(np.mean(F.Pooled(per, dom[d], c).ap()))
        tot = {}
        for d in DOMS:
            for c in F.CATS:
                t = [cnt[(c, i)] for i in dom[d]]
                tot[(d, c)] = (sum(x[0] for x in t), sum(x[1] for x in t), sum(x[2] for x in t))
        crypt = (ap[("he_ileum", 1)] + ap[("he_colon", 1)]) / 2
        gland = (ap[("he_ileum", 2)] + ap[("he_colon", 2)]) / 2
        f = lambda c: (sum(tot[(d, c)][0] for d in DOMS), sum(tot[(d, c)][1] for d in DOMS), sum(tot[(d, c)][2] for d in DOMS))
        (tp, fp, n), (gtp, gfp, gn) = f(1), f(2)
        rows.append(dict(model=name, kind=kind, condition=cond, he_crypt_ap=crypt, ileum_crypt=ap[("he_ileum", 1)], colon_crypt=ap[("he_colon", 1)], he_gland_ap=gland, ileum_gland=ap[("he_ileum", 2)], colon_gland=ap[("he_colon", 2)],
                         crypts_found=tp, crypts_wrong=fp, crypts_annotated=n, crypt_recall=tp / n, crypt_precision=tp / max(1, tp + fp), glands_found=gtp, glands_wrong=gfp, glands_annotated=gn))
    for c in CONDS:                                        # one photo per worker process (the slow part is the pairwise overlap of the fused members)
        G.update(gt=gt, P=P, ids=ids["he"], thr=thr, cond=c)
        with get_context("fork").Pool(40) as pool:
            parts = pool.map(score_photo, ids["he"], chunksize=1)
        per = {n: {} for n in CORE + ["six_plain", "four_transformers_plain"]}
        cnt = {n: {} for n in per}
        for p_, c_ in parts:
            for n in per:
                per[n].update(p_[n])
                cnt[n].update(c_[n])
        for m in CORE:
            add(m, c, per[m], cnt[m], MEM[m]["kind"])
        for name in ("six_plain", "four_transformers_plain"):
            add(name, c, per[name], cnt[name], "ensemble")
    with open(out / "scores.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    R = {(r["model"], r["condition"]): r for r in rows}
    off = {m: json.loads((ROOT / MEM[m]["run"] / MEM[m]["eval"] / MEM[m]["weights"]["averaged"] / "metrics.json").read_text()) for m in CORE}
    L = ["# Robustness of the six models to Visium-like photos (test 1)", "",
         f"The 83 H&E validation photos (41 ileum, 42 colon), unchanged and in four modified versions; inference only; averaged weights; {len(CORE)} models and the two plain ensembles. "
         "H&E crypt AP = mean of ileum and colon mask AP50:95. The photos are the validation photos, so models were stopped on them; the differences between conditions are the point.", "",
         "Control (this path against the stored official scores, H&E crypt AP): " + "; ".join(f"{m} clean {R[(m, 'clean')]['he_crypt_ap']:.3f}, official {off[m]['primary']['value']:.3f}" for m in CORE) + ".", "",
         "## H&E crypt AP50:95 (clean, and the change from clean)", "", "| Model | clean | " + " | ".join(c for c in CONDS[1:]) + " |", "|---|---|" + "---|" * (len(CONDS) - 1)]
    for m in CORE + ["four_transformers_plain", "six_plain"]:
        a = R[(m, "clean")]["he_crypt_ap"]
        L.append(f"| {m} ({R[(m, 'clean')]['kind']}) | {a:.3f} | " + " | ".join(f"{R[(m, c)]['he_crypt_ap']:.3f} ({R[(m, c)]['he_crypt_ap'] - a:+.3f})" for c in CONDS[1:]) + " |")
    for key, title in (("he_gland_ap", "H&E gland AP50:95"), ("crypt_recall", "Share of annotated crypts found at the model's own thresholds (best F1 on validation)"), ("crypt_precision", "Share of found crypts that are right (same thresholds)")):
        L += ["", f"## {title}", "", "| Model | clean | " + " | ".join(c for c in CONDS[1:]) + " |", "|---|---|" + "---|" * (len(CONDS) - 1)]
        for m in CORE + ["four_transformers_plain", "six_plain"]:
            a = R[(m, "clean")][key]
            L.append(f"| {m} | {a:.3f} | " + " | ".join(f"{R[(m, c)][key]:.3f} ({R[(m, c)][key] - a:+.3f})" for c in CONDS[1:]) + " |")
    L += ["", "Recall and precision use each model's validated thresholds (Visium uses the same), so a drop in recall means: the model becomes less sure in these conditions."]
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.join(os.environ.get("SCRATCH", "/tmp"), "tmp", "robustness_imgs"))
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--score-only")
    a = ap.parse_args()
    if a.score_only:
        return score(ROOT / a.score_only, print)
    work = Path(a.work)
    out = ROOT / CFG["paths"]["results"] / "analysis" / f"robustness_{stamp()}"
    out.mkdir(parents=True)
    log = RunLog(out)
    set_status(out, "RUNNING")
    try:
        (out / "run_config.yaml").write_text(yaml.safe_dump({"task": "robustness of the six members to Visium-like H&E photos (inference only)", "started": now(), "command": " ".join(sys.argv), "conditions": CONDS, "members": CORE, "weights": "averaged",
                                                             "visium_colour_targets_from": {k: v[0] for k, v in VISIUM.items()}, "blur_um_per_px": 1.195, "code_sha256": code_fingerprint("genest", "ensemble")}, sort_keys=False))
        write_versions(out / "versions.txt", "cpu", modules=("numpy", "cv2", "pycocotools"))
        ids, tgt = prepare(work, log)
        if a.prepare_only:
            set_status(out, "DONE")
            return
        run_jobs(work, out, log)
        score(out, log)
        set_status(out, "DONE")
        log(f"done -> {out}")
    except BaseException as e:
        import traceback
        log("FAILED\n" + traceback.format_exc())
        set_status(out, "FAILED")
        raise


if __name__ == "__main__":
    main()
