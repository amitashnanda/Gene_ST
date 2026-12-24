#!/usr/bin/env python
"""Is a prediction-level ensemble of the transformer and the CNN models technically valid? Checks on the stored validation
predictions (averaged weights, 245 photos). CPU only, read-only for every run folder.

  cd Gene_ST;  PYTHONPATH=src:src/models CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 <env spatial python> src/models/ensemble/check_validity.py [--workers 48]

 A. the same task, classes, photos and image frame for every member (every stored mask is as large as its photo)
 B. the same training photos; no validation photo, and no patient / slide of a validation photo, in any member's training list
 C. score scales: how far each member's scores are from the chance that a detection is right, before and after calibration;
    whose detections lead a pooled list that is not calibrated, and one that is
 D. errors: which annotated objects each member misses and which wrong objects it adds, at its own best-F1 thresholds; how
    far two members' errors coincide (transformer with transformer, transformer with CNN, CNN with CNN)
Writes results/ensemble/v3/analysis/validity_<stamp>/: validity.md, validity.json, pairs.csv, calibration.csv
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble")]
import fuse as F                                                              # noqa: E402
from genest import evaluation as ge                                           # noqa: E402
from genest.runs import RunLog, code_fingerprint, now, set_status, sha256, stamp, write_versions   # noqa: E402

CFG = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())
MEM, CORE = CFG["members"], CFG["core"]
G = {}


def load(n):
    m = MEM[n]
    p = ROOT / m["run"] / m["eval"] / m["weights"]["averaged"] / "predictions_val.json"
    by = {}
    for d in json.loads(p.read_text()):
        by.setdefault(d["image_id"], []).append(d)
    thr = json.loads((p.parent / "metrics.json").read_text())["best_f1_threshold"]
    return n, by, {1: float(thr["Crypt"]), 2: float(thr["Gland"])}


def one_photo(i):
    H, W = G["size"][i]
    g = F.gt_rles(G["ann"].get(i, []), H, W)
    bad = 0
    tgt, found, wrong = {}, {}, {}
    for n in CORE:
        dets = G["pred"][n].get(i, [])
        for d in dets:
            bad += (tuple(d["segmentation"]["size"]) != (H, W)) + (d["category_id"] not in F.CATS) + (not 0 <= d["score"] <= 1)
        tgt[n] = (np.array([d["category_id"] for d in dets], int), np.array([d["score"] for d in dets], float), F.targets(dets, g) if dets else np.zeros(0))
        for c in F.CATS:
            Q = sorted((d for d in dets if d["category_id"] == c and d["score"] >= G["thr"][n][c]), key=lambda d: -d["score"])
            R = [F.enc(d["segmentation"]) for d in Q]
            iou = F.iou_matrix(R, g[c])
            used, fp = set(), []
            for k in range(len(Q)):
                cand = [(iou[k, b], b) for b in range(len(g[c])) if b not in used]
                if cand and max(cand)[0] >= 0.5:
                    used.add(max(cand)[1])
                else:
                    fp.append(R[k])
            found[(n, c)] = used
            wrong[(n, c)] = fp
    same = {}
    for a, b in itertools.combinations(CORE, 2):
        for c in F.CATS:
            M = F.iou_matrix(wrong[(a, c)], wrong[(b, c)])
            same[(a, b, c)] = int((M.max(1) >= 0.5).sum()) if M.size else 0
    return i, bad, tgt, {k: sorted(v) for k, v in found.items()}, {k: len(v) for k, v in wrong.items()}, same, {c: len(g[c]) for c in F.CATS}


def read_yolo_lists():
    d = yaml.safe_load((ROOT / "dataset/derived/v3/native_yolo/data.yaml").read_text())
    b = Path(d["path"])
    f = lambda k: sorted({Path(x).stem for x in (b / d[k]).read_text().split()})                                  # noqa: E731
    return f("train"), f("val")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    out = ROOT / CFG["paths"]["results"] / "analysis" / f"validity_{stamp()}"
    out.mkdir(parents=True)
    log = RunLog(out)
    set_status(out, "RUNNING")
    t0 = time.time()
    J = {}
    gt = ge.load_gt(ROOT / CFG["paths"]["val_json"])
    ids = sorted(gt.getImgIds())
    G["size"] = {i: (gt.imgs[i]["height"], gt.imgs[i]["width"]) for i in ids}
    G["ann"] = {i: gt.loadAnns(gt.getAnnIds(imgIds=[i])) for i in ids}
    G["group"] = {i: f"{gt.imgs[i]['extra']['set']}/{gt.imgs[i]['extra']['group']}" for i in ids}
    dom = {i: gt.imgs[i]["extra"]["domain"] for i in ids}
    ctx = get_context("fork")
    with ctx.Pool(len(CORE)) as pool:
        L = pool.map(load, CORE)
    G["pred"], G["thr"] = {n: b for n, b, _ in L}, {n: t for n, _, t in L}
    with ctx.Pool(a.workers) as pool:
        R = pool.map(one_photo, ids, chunksize=2)

    # ---- A
    J["A"] = dict(masks_of_another_size_or_class_or_score_outside_0_1=int(sum(r[1] for r in R)), photos={n: len(G["pred"][n]) for n in CORE},
                  unknown_photos={n: len(set(G["pred"][n]) - set(ids)) for n in CORE}, detections={n: int(sum(len(v) for v in G["pred"][n].values())) for n in CORE})
    # ---- B
    tr, va = json.loads((ROOT / CFG["paths"]["train_json"]).read_text()), json.loads((ROOT / CFG["paths"]["val_json"]).read_text())
    U = lambda d: {i["extra"]["uid"] for i in d["images"]}                                                          # noqa: E731
    K = lambda d: {(i["extra"]["set"], i["extra"]["group"]) for i in d["images"]}                                  # noqa: E731
    ytr, yva = read_yolo_lists()
    hash_tr, hash_va = sha256(ROOT / CFG["paths"]["train_json"]), sha256(ROOT / CFG["paths"]["val_json"])
    B = dict(train_photos=len(U(tr)), val_photos=len(U(va)), photos_in_both=len(U(tr) & U(va)), groups_in_both=len(K(tr) & K(va)),
             yolo_train_list_equals_train_json=set(ytr) == U(tr), yolo_val_list_equals_val_json=set(yva) == U(va), members={})
    for n in CORE:
        rc = yaml.safe_load((ROOT / MEM[n]["run"] / "run_config.yaml").read_text())
        d = rc.get("data", {})
        if n.startswith("yolo"):
            B["members"][n] = dict(data_yaml=str(d.get("data_yaml", "")).split(ROOT.name + "/")[-1], same_lists=B["yolo_train_list_equals_train_json"] and B["yolo_val_list_equals_val_json"])
        else:
            B["members"][n] = dict(train_json_same_file=d.get("train_json_sha256") == hash_tr, val_json_same_file=d.get("val_json_sha256") == hash_va)
    J["B"] = B
    # ---- C: score scales
    groups = sorted(set(G["group"].values()))
    rows, qcal = [], {}
    for n in CORE:
        for c in F.CATS:
            s = {r[0]: r[2][n][1][r[2][n][0] == c] for r in R}
            t = {r[0]: r[2][n][2][r[2][n][0] == c] for r in R}
            q = {}
            for grp in groups:
                o = [i for i in ids if G["group"][i] != grp]
                m = F.fit_map(np.concatenate([s[i] for i in o]), np.concatenate([t[i] for i in o]))
                for i in ids:
                    if G["group"][i] == grp:
                        q[i] = F.apply_map(m, s[i])
            S, T, Q = (np.concatenate([x[i] for i in ids]) for x in (s, t, q))
            qcal[(n, c)] = (S, T, Q)

            def ece(v):                                                     # expected calibration error, 20 bins of the score, every bin weighted by its detections
                b = np.clip((v * 20).astype(int), 0, 19)
                return float(sum(abs(v[b == k].mean() - T[b == k].mean()) * (b == k).sum() for k in np.unique(b)) / len(v))
            hi = S >= 0.5
            rows.append(dict(member=n, kind=MEM[n]["kind"], cls=F.CLASS[c], detections=len(S), share_with_score_above_0_9=float((S >= .9).mean()), mean_score_above_0_5=float(S[hi].mean()) if hi.any() else float("nan"),
                             mean_target_above_0_5=float(T[hi].mean()) if hi.any() else float("nan"), mean_calibrated_above_0_5=float(Q[hi].mean()) if hi.any() else float("nan"),
                             error_raw=ece(S), error_calibrated=ece(Q), error_raw_above_0_5=float(abs(S[hi].mean() - T[hi].mean())), error_calibrated_above_0_5=float(abs(Q[hi].mean() - T[hi].mean())), best_f1_threshold=G["thr"][n][c]))
    with open(out / "calibration.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    lead = {}
    for c in F.CATS:
        N = sum(r[6][c] for r in R)
        for which, k in (("raw", 0), ("calibrated", 2)):
            v = np.concatenate([qcal[(n, c)][k] for n in CORE])
            who = np.concatenate([np.full(len(qcal[(n, c)][k]), j) for j, n in enumerate(CORE)])
            top = who[np.argsort(-v, kind="stable")[:N]]
            lead[f"{F.CLASS[c]}, {which} scores"] = {n: round(float((top == j).mean()), 3) for j, n in enumerate(CORE)}
    J["C"] = dict(calibration=rows, share_of_the_highest_scored_detections=lead)
    # ---- D: errors
    prs = []
    for c in F.CATS:
        keys = [(r[0], g) for r in R for g in range(r[6][c])]
        F_ = {n: np.array([g in set(r[3][(n, c)]) for r in R for g in range(r[6][c])]) for n in CORE}
        domk = np.array([dom[k[0]] for k in keys])
        for a_, b_ in itertools.combinations(CORE, 2):
            x, y = F_[a_], F_[b_]
            n11, n00, n10, n01 = int((x & y).sum()), int((~x & ~y).sum()), int((x & ~y).sum()), int((~x & y).sum())
            phi = (n11 * n00 - n10 * n01) / max(1e-9, np.sqrt(float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))))
            kinds = "".join(sorted("C" if MEM[m]["kind"] == "cnn" else "T" for m in (a_, b_)))
            wa, wb = sum(r[4][(a_, c)] for r in R), sum(r[4][(b_, c)] for r in R)
            same = sum(r[5][(a_, b_, c)] for r in R)
            he = np.isin(domk, ["he_ileum", "he_colon"])
            prs.append(dict(cls=F.CLASS[c], a=a_, b=b_, kinds=kinds, objects=len(x), found_by_both=n11, only_a=n10, only_b=n01, missed_by_both=n00, share_of_misses_shared=n00 / max(1, n00 + n10 + n01),
                            correlation_of_found=float(phi), wrong_a=wa, wrong_b=wb, wrong_shared=same, share_of_wrong_shared=2 * same / max(1, wa + wb),
                            he_found_by_either=float((x | y)[he].mean()), he_best_single=float(max(x[he].mean(), y[he].mean()))))
        J.setdefault("D", {})[F.CLASS[c]] = dict(objects=len(keys), found={n: int(v.sum()) for n, v in F_.items()}, wrong={n: int(sum(r[4][(n, c)] for r in R)) for n in CORE},
                                                 found_by_at_least_one=int(np.any([F_[n] for n in CORE], 0).sum()), found_by_all=int(np.all([F_[n] for n in CORE], 0).sum()),
                                                 found_by_at_least_one_transformer=int(np.any([F_[n] for n in CFG["transformers"]], 0).sum()), found_by_at_least_one_cnn=int(np.any([F_[n] for n in CFG["cnns"]], 0).sum()))
    with open(out / "pairs.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(prs[0]))
        wr.writeheader()
        wr.writerows(prs)
    for c in F.CATS:
        J["D"][F.CLASS[c]]["by_kind"] = {k: {v: float(np.mean([p[v] for p in prs if p["kinds"] == k and p["cls"] == F.CLASS[c]])) for v in ("share_of_misses_shared", "correlation_of_found", "share_of_wrong_shared")} for k in ("TT", "CT", "CC")}
    J["pairs"] = prs
    (out / "validity.json").write_text(json.dumps(J, indent=1))
    (out / "run_config.yaml").write_text(yaml.safe_dump({"task": "validity checks of the prediction-level ensemble", "started": now(), "command": " ".join(sys.argv), "node": os.uname().nodename,
                                                         "members": CORE, "weights": "averaged", "code_sha256": code_fingerprint("genest", "ensemble")}, sort_keys=False))
    write_versions(out / "versions.txt", "cpu", modules=("numpy", "scipy", "sklearn", "pycocotools"))
    # ---- text
    L = ["# Is the ensemble of transformer and CNN models technically valid? (checks)", "", "Averaged weights, 245 validation photos, six raw-RGB models (`src/models/ensemble/configs/members.yaml`).", "",
         "## A. Same task, classes, photos and frame", "", f"- Masks with another size than their photo, unknown classes, or scores outside 0 to 1: **{J['A']['masks_of_another_size_or_class_or_score_outside_0_1']}** of {sum(J['A']['detections'].values()):,} detections; detections on unknown photos: {sum(J['A']['unknown_photos'].values())}.", "",
         "## B. Same training photos, none of them a validation photo", "", f"- Training photos {B['train_photos']}, validation photos {B['val_photos']}; photos in both {B['photos_in_both']}; patient / slide groups in both {B['groups_in_both']}.",
         f"- YOLO's training list equals the training photos of the other models: {B['yolo_train_list_equals_train_json']}; its validation list: {B['yolo_val_list_equals_val_json']}.",
         "- Files read by the members: " + "; ".join(f"{n}: {v}" for n, v in B["members"].items()) + ".", "",
         "## C. Score scales", "", "Target = chance of being right (share of the ten COCO overlap thresholds at which the detection is a true positive). Calibration = isotonic map fitted on other patients.", "",
         "| Member | Class | Mean score of detections above 0.5 | Their mean chance of being right | After calibration | Gap before | Gap after |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['member']} ({r['kind']}) | {r['cls']} | {r['mean_score_above_0_5']:.3f} | {r['mean_target_above_0_5']:.3f} | {r['mean_calibrated_above_0_5']:.3f} | {r['error_raw_above_0_5']:.3f} | {r['error_calibrated_above_0_5']:.3f} |")
    L += ["", "Whose detections are the highest-scored ones when all six lists are pooled (as many as there are annotated objects):", "", "| | " + " | ".join(CORE) + " |", "|---|" + "---|" * len(CORE)]
    for k, v in lead.items():
        L.append(f"| {k} | " + " | ".join(f"{100 * v[n]:.0f} %" for n in CORE) + " |")
    L += ["", "## D. Errors", "", "Each model at its own thresholds with the best F1, overlap 0.5.", ""]
    for c in F.CATS:
        d = J["D"][F.CLASS[c]]
        L += [f"**{F.CLASS[c]}s:** {d['objects']} annotated. Found: " + ", ".join(f"{n} {v}" for n, v in d["found"].items()) + f". By at least one of the six {d['found_by_at_least_one']} ({100 * d['found_by_at_least_one'] / d['objects']:.1f} %), by all six {d['found_by_all']}; "
              f"by at least one transformer {d['found_by_at_least_one_transformer']}, by at least one CNN {d['found_by_at_least_one_cnn']}. Wrong: " + ", ".join(f"{n} {v}" for n, v in d["wrong"].items()) + ".", "",
              "| Pair of models | Share of their misses that both miss | Correlation of what they find | Share of their wrong objects that coincide |", "|---|---|---|---|"]
        for k, lab in (("TT", "two transformers"), ("CT", "a transformer and a CNN"), ("CC", "the two CNNs")):
            v = d["by_kind"][k]
            L.append(f"| {lab} | {v['share_of_misses_shared']:.2f} | {v['correlation_of_found']:.2f} | {v['share_of_wrong_shared']:.2f} |")
        L.append("")
    (out / "validity.md").write_text("\n".join(L) + "\n")
    set_status(out, "DONE")
    log(f"done ({time.time() - t0:.0f} s) -> {out}")


if __name__ == "__main__":
    main()
