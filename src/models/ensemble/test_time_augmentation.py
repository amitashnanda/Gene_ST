#!/usr/bin/env python
"""Test 2: test-time augmentation of the three frozen foundation models (Hibou-L, UNI, UNI2-h), averaged weights,
8 views (flips and rotations) of every validation photo. Inference only. Step 1 (GPU) writes the predictions of every view; step 2 (CPU) scores them.

  cd Gene_ST; <env spatial python> src/models/ensemble/test_time_augmentation.py --predict        step 1 on the four GPUs, about 20 minutes
                   <env spatial python> src/models/ensemble/test_time_augmentation.py --score <folder>  step 2 (no GPU)
Output: results/ensemble/v3/analysis/tta_<stamp>/ : predictions/<member>_shard<i>of<n>.json ({view: detections}), summary.md, scores.csv, run_config.yaml, STATUS, run.log
"""
import argparse
import csv
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble")]
import fuse as F                                                              # noqa: E402
from genest import evaluation as ge                                           # noqa: E402
from genest.runs import RunLog, code_fingerprint, now, set_status, stamp, write_versions   # noqa: E402

CFG = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())
MEM = CFG["members"]
FM = ["hibou_l", "uni", "uni2_h"]
SPY = "/path/to/envs/spatial/bin/python"
N_SHARD = 4
DOMS = ("he_ileum", "he_colon", "ihc")


def predict():
    out = ROOT / CFG["paths"]["results"] / "analysis" / f"tta_{stamp()}"
    (out / "predictions").mkdir(parents=True)
    log = RunLog(out)
    set_status(out, "RUNNING")
    (out / "run_config.yaml").write_text(yaml.safe_dump({"task": "test-time augmentation of the frozen foundation models (inference only)", "started": now(), "command": " ".join(sys.argv), "members": FM, "weights": "averaged", "views": list(range(8)),
                                                         "code_sha256": code_fingerprint("genest", "ensemble")}, sort_keys=False))
    write_versions(out / "versions.txt", "cpu", modules=("numpy", "pycocotools"))
    q = queue.Queue()
    for m in FM:
        for s in range(N_SHARD):
            q.put((m, s))
    env0 = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONPATH="src:src/models", OMP_NUM_THREADS="4")
    bad = []

    def worker(gpu):
        while True:
            try:
                m, s = q.get_nowait()
            except queue.Empty:
                return
            t0 = time.time()
            with open(out / f"{m}_shard{s}.log", "w") as fh:
                rc = subprocess.run([SPY, "src/models/ensemble/predict_views.py", "--member", m, "--mode", "tta", "--shard", f"{s}/{N_SHARD}", "--out", str(out / "predictions")], cwd=ROOT,
                                    env=dict(env0, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=fh, stderr=subprocess.STDOUT).returncode
            log(f"{m} shard {s}/{N_SHARD} on GPU {gpu}: exit {rc}, {time.time() - t0:.0f} s")
            if rc:
                bad.append((m, s))
    ts = [threading.Thread(target=worker, args=(g,)) for g in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    set_status(out, "FAILED" if bad else "PREDICTED")
    log(f"predictions {'incomplete ' + str(bad) if bad else 'complete'} -> {out}")
    print(out)


def load_views(out):
    """{member: {view: {photo: [detections]}}}"""
    P = {}
    for m in FM:
        v = {}
        for s in range(N_SHARD):
            for k, dets in json.loads((out / "predictions" / f"{m}_shard{s}of{N_SHARD}.json").read_text()).items():
                d = v.setdefault(int(k), {})
                for x in dets:
                    d.setdefault(x["image_id"], []).append(x)
        P[m] = v
    return P


G_ = {}


def photo(i):
    gt, P, stored = G_['gt'], G_['P'], G_['stored']
    H, W = gt.imgs[i]["height"], gt.imgs[i]["width"]
    g = F.gt_rles(gt.loadAnns(gt.getAnnIds(imgIds=[i])), H, W)
    def fused(view_lists):                              # {member index: detections}
        ph = F.build(H, W, view_lists)
        return F.fuse(ph, sorted(view_lists), ph.s.copy())
    def as_dets(f, mname=None):
        return [{"category_id": c, "score": s, "segmentation": {"size": [H, W], "counts": r["counts"].decode() if isinstance(r["counts"], bytes) else r["counts"]}} for c in F.CATS for s, r, b, _ in f[c]]
    fv, tab = {}, {}
    for m in FM:
        fv[m] = fused({v: P[m][v].get(i, []) for v in range(8)})
        tab[f"{m} plain (view 0)"] = F.tables(fused({0: P[m][0].get(i, [])}), g)
        tab[f"{m} TTA 8 views"] = F.tables(fv[m], g)
        tab[f"{m} TTA 4 rotations"] = F.tables(fused({v: P[m][v].get(i, []) for v in range(4)}), g)
        tab[f"{m} TTA flips (view 0, 4)"] = F.tables(fused({v: P[m][v].get(i, []) for v in (0, 4)}), g)
    # ensembles: three FMs plain (view 0), three FMs each TTA, then with Swin-T, Mask R-CNN and YOLO
    tab["three FMs plain"] = F.tables(fused({k: P[m][0].get(i, []) for k, m in enumerate(FM)}), g)
    tab["three FMs, each TTA"] = F.tables(fused({k: as_dets(fv[m]) for k, m in enumerate(FM)}), g)
    allm = {k: P[m][0].get(i, []) for k, m in enumerate(FM)}
    allm.update({3 + k: stored[m].get(i, []) for k, m in enumerate(("swin_t", "maskrcnn", "yolo_p00"))})
    tab["six plain (reference)"] = F.tables(fused(allm), g)
    withtta = {k: as_dets(fv[m]) for k, m in enumerate(FM)}
    withtta.update({3 + k: stored[m].get(i, []) for k, m in enumerate(("swin_t", "maskrcnn", "yolo_p00"))})
    tab["six, the three FMs with TTA"] = F.tables(fused(withtta), g)
    return i, tab



def score(out):
    from multiprocessing import get_context
    out = Path(out)
    log = RunLog(out)
    gt = ge.load_gt(ROOT / CFG["paths"]["val_json"])
    ids = sorted(gt.getImgIds())
    dom = {d: [i for i in ids if gt.imgs[i]["extra"]["domain"] == d] for d in DOMS}
    dom["all"] = ids
    P = load_views(out)
    # the other members of the ensemble (stored official predictions) for the ensembles of test 2
    stored = {m: {} for m in ("swin_t", "maskrcnn", "yolo_p00")}
    for m in stored:
        for x in json.loads((ROOT / MEM[m]["run"] / MEM[m]["eval"] / MEM[m]["weights"]["averaged"] / "predictions_val.json").read_text()):
            stored[m].setdefault(x["image_id"], []).append(x)
    ctx = get_context("fork")
    G_.update(gt=gt, P=P, stored=stored)
    with ctx.Pool(48) as pool:
        S = dict(pool.map(photo, ids, chunksize=2))
    rows = []
    names = list(S[ids[0]])
    off = {m: json.loads((ROOT / MEM[m]["run"] / MEM[m]["eval"] / MEM[m]["weights"]["averaged"] / "metrics.json").read_text()) for m in FM}
    for n in names:
        per = {(c, i): S[i][n][c] for i in ids for c in F.CATS}
        m = F.metrics(per, dom)
        rows.append(dict(name=n, he_crypt=m["primary"], ileum_crypt=m["crypt_he_ileum"], colon_crypt=m["crypt_he_colon"], ihc_crypt=m["crypt_ihc"], ileum_gland=m["gland_he_ileum"], colon_gland=m["gland_he_colon"], ihc_gland=m["gland_ihc"], overall=m["overall"]))
    # paired differences (photo bootstrap; groups as in the other analyses)
    group = {i: f"{gt.imgs[i]['extra']['set']}/{gt.imgs[i]['extra']['group']}" for i in ids}
    dom3 = {d: dom[d] for d in DOMS}
    Psum = {n: {(c, i): S[i][n][c] for i in ids for c in F.CATS} for n in names}
    prs = []
    for m in FM:
        prs += [(f"{m} TTA 8 views - plain", f"{m} TTA 8 views", f"{m} plain (view 0)"), (f"{m} TTA 4 rotations - plain", f"{m} TTA 4 rotations", f"{m} plain (view 0)")]
    prs += [("three FMs each TTA - three FMs plain", "three FMs, each TTA", "three FMs plain"), ("six, FMs with TTA - six plain (reference)", "six, the three FMs with TTA", "six plain (reference)"),
            ("six, FMs with TTA - UNI plain", "six, the three FMs with TTA", "uni plain (view 0)")]
    with ctx.Pool(min(16, len(prs))) as pool:
        res = pool.starmap(F.paired, [(Psum[a], Psum[b], group, dom3, 1000) for _, a, b in prs])
    with open(out / "scores.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows([{k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    f = lambda d, k: f"{d[k][0]:+.4f} [{d[k][1][0]:+.4f}, {d[k][1][1]:+.4f}] (groups [{d[k][2][0]:+.4f}, {d[k][2][1]:+.4f}])"        # noqa: E731
    L = ["# Test-time augmentation of the three foundation models (test 2)", "",
         "8 views (flip x rotation) of every validation photo, mapped back, fused with the ensemble rule (`fuse.py`, plain average). Inference only, averaged weights, all 245 validation photos. "
         "Control: view 0 must give the official scores: " + "; ".join(f"{m} {next(r for r in rows if r['name'] == f'{m} plain (view 0)')['he_crypt']:.4f} (official {off[m]['primary']['value']:.4f})" for m in FM) + ".", "",
         "| | H&E crypt | Ileum | Colon | IHC crypt | Gland ileum | Gland colon | Gland IHC | Overall |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| " + r["name"] + " | " + " | ".join(f"{r[k]:.3f}" for k in ("he_crypt", "ileum_crypt", "colon_crypt", "ihc_crypt", "ileum_gland", "colon_gland", "ihc_gland", "overall")) + " |")
    L += ["", "## Paired differences, H&E crypt AP (photo interval; patient-group interval)", "", "| Comparison | Difference |", "|---|---|"]
    for (label, _, _), d in zip(prs, res):
        L.append(f"| {label} | {f(d, 'primary')} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    set_status(out, "DONE")
    log("scored")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--score")
    a = ap.parse_args()
    if a.predict:
        predict()
    elif a.score:
        score(a.score if os.path.isabs(a.score) else ROOT / a.score)
    else:
        ap.error("--predict or --score")
