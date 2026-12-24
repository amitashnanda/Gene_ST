#!/usr/bin/env python
"""Ensembles of the stored validation predictions (245 photos), scored with the project's own evaluator. CPU only: no model is
run, nothing is trained on images. Main version: the PLAIN average of the members' scores (nothing is fitted at all). Beside it
the CALIBRATED version, whose score maps (one per member and class, fuse.py) are fitted on the photos of OTHER patients only.

  cd Gene_ST;  PYTHONPATH=src:src/models CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 <env spatial python> src/models/ensemble/score_validation.py [--workers 64]

Writes
  runs/ensemble/v3/<ensemble>_s0_<stamp>/     one run folder per named ensemble (members.yaml), as for any other model: STATUS, run.log,
        run_config.yaml (members, sha256 of every prediction file and of the code), versions.txt, for a calibrated one
        calibration_all245.json (the maps fitted on all validation photos: for NEW images only, never used in a score below), and
        eval/{best,last,avg_members}/ = the members' best.pt / last.pt / averaged weights: predictions_val.json, metrics.json,
        metrics.md (genest.evaluation, the same as for every model); eval/visium_{best,last,avg}/ = the same ensemble from
        detections with score >= 0.05 only, as the Visium folders hold them (its thresholds are used on Visium);
        eval/summary.md, summary_table.csv
  results/ensemble/v3/analysis/validation_<stamp>/     what the comparison shows: summary.md, singles.csv, ensembles.csv (every ensemble
        tried), paired.csv (differences with intervals), selection.csv, votes.csv, results.json
"""
import argparse
import csv
import itertools
import json
import os
import sys
import time
import traceback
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
RULE, MEM = CFG["rule"], CFG["members"]
WEIGHTS = {"averaged": "avg_members", "best": "best", "last": "last"}
G = {}                                                                         # data the worker processes inherit


# ------------------------------------------------------------------------------------------------ members and data

def member_files(weights):
    """[(name, title, prediction file)] for one weights kind; with averaged weights also the extras and the control."""
    out = [(n, MEM[n]["title"], ROOT / MEM[n]["run"] / MEM[n]["eval"] / MEM[n]["weights"][weights] / "predictions_val.json") for n in CFG["core"]]
    if weights == "averaged":
        out += [(n, MEM[n]["title"], ROOT / MEM[n]["run"] / MEM[n]["eval"] / MEM[n]["weights"][weights] / "predictions_val.json") for n in CFG["extras"]]
        for n in CFG["core"]:
            for k in MEM[n].get("checkpoints", []):
                out.append((f"{n}@{k}", f"{MEM[n]['title']}, {k}", ROOT / MEM[n]["run"] / MEM[n]["eval"] / k / "predictions_val.json"))
    return out


def specs_for(weights, names):
    ix = {n: k for k, n in enumerate(names)}
    S = []

    def add(name, members, score="raw", iou=RULE["iou_same"], min_raw=0.0, kind=""):
        S.append(dict(name=name, members=[ix[m] for m in members], member_names=list(members), score=score, iou=iou, min_raw=min_raw, kind=kind))
    core, tr = CFG["core"], CFG["transformers"]
    for m in core:
        add(f"single {m}", [m], kind="single")
    for n, d in CFG["named"].items():
        add(n, CFG[d["members"]], d["score"], kind="named")
        add(n + ", detections >= 0.05", CFG[d["members"]], d["score"], min_raw=RULE["visium_min_score"], kind="visium")
    if weights != "averaged":
        return S
    for r in range(1, 7):
        for sub in itertools.combinations(core, r):
            add("+".join(sub), sub, kind="subset")
            add("+".join(sub) + " (calibrated)", sub, "cal", kind="subset calibrated")
    for m in CFG["extras"]:
        add(f"single {m}", [m], kind="single extra")
    add("six_calibrated, one map for all photos (optimistic)", core, "one", kind="one map")
    for v in (0.5, 0.7):
        add(f"six_plain, overlap {v}", core, iou=v, kind="overlap")
    for m in CFG["extras"]:
        add(f"six_plain + {m}", core + [m], kind="extra")
    add("six_plain + all extras", core + CFG["extras"], kind="extra")
    for m in core:
        if MEM[m].get("checkpoints"):
            add(f"four checkpoints of {m}", [f"{m}@{k}" for k in MEM[m]["checkpoints"]], kind="control")
    return S


def load_member(a):
    n, path = a
    by = {}
    for p in json.loads(Path(path).read_text()):
        by.setdefault(p["image_id"], []).append(dict(category_id=p["category_id"], score=p["score"], segmentation=p["segmentation"]))
    return n, by


def stage_targets(i):
    H, W = G["size"][i]
    g = F.gt_rles(G["ann"].get(i, []), H, W)
    out = {}
    for k, n in enumerate(G["names"]):
        d = G["pred"][n].get(i, [])
        out[k] = (np.array([x["category_id"] for x in d], int), np.array([x["score"] for x in d], float), F.targets(d, g) if d else np.zeros(0))
    return i, out


def fit_one(a):
    """One member, one class, one left-out group (None: nothing left out)."""
    k, c, grp = a
    s = [t[k][1][t[k][0] == c] for i, t in G["tgt"].items() if grp is None or G["group"][i] != grp]
    t = [t[k][2][t[k][0] == c] for i, t in G["tgt"].items() if grp is None or G["group"][i] != grp]
    return a, F.fit_map(np.concatenate(s), np.concatenate(t))


def scores_of(ph, group, raw=False):
    if raw:
        return ph.s.copy()
    q = np.zeros(len(ph.s))
    for k in np.unique(ph.m):
        for c in F.CATS:
            sel = (ph.m == k) & (ph.c == c)
            if sel.any():
                q[sel] = F.apply_map(G["maps"][(int(k), c, group)], ph.s[sel])
    return q


def stage_fuse(i):
    H, W = G["size"][i]
    g = F.gt_rles(G["ann"].get(i, []), H, W)
    ph = F.build(H, W, {k: G["pred"][n].get(i, []) for k, n in enumerate(G["names"])}, pools=G["pools"])
    q = {"cal": scores_of(ph, G["group"][i]), "raw": ph.s.copy(), "one": scores_of(ph, None) if any(x["score"] == "one" for x in G["specs"]) else None}
    tab, named, votes, comp = [], {}, [], {}
    for s in G["specs"]:
        f = F.fuse(ph, s["members"], q[s["score"]], s["iou"], RULE["keep"], RULE["max_det"], s["min_raw"])
        t = F.tables(f, g)
        tab.append(t)
        if s["kind"] in ("named", "visium"):
            named[s["name"]] = F.as_coco(i, f)
        if s["kind"] == "named":
            for c in F.CATS:
                for n, (score, r, b, mem) in enumerate(f[c]):
                    if score >= 0.05:
                        conf = [j for j in mem if ph.s[j] >= G["thr"][G["names"][ph.m[j]]][c]]
                        votes.append((s["name"], c, len(conf), round(score, 4), bool(t[c][1][0, n])))
            import cv2
            from pycocotools import mask as mu
            n_multi = n_parts = 0
            for c in F.CATS:
                for score, r, b, mem in f[c]:
                    if len(mem) > 2:
                        n_multi += 1
                        x, y, w, h = b
                        n_parts += cv2.connectedComponents(mu.decode(r)[y:y + h, x:x + w])[0] - 1 > 1
            comp[s["name"]] = (n_multi, n_parts)
    return i, tab, named, votes, comp


# ------------------------------------------------------------------------------------------------ scoring

def spec_metrics(k):
    return k, F.metrics(G["per"][k], G["dom"])


def score_official(n):
    key, dets = G["off"][n]
    gt = ge.load_gt(ROOT / CFG["paths"]["val_json"])
    return key, ge.score(gt, dets)


def paired_job(a):
    label, x, y = a
    per = {**{s: G["per"][G["spec_ix"][s]] for s in (x, y) if s in G["spec_ix"]}, **{s: G["extra_per"][s] for s in (x, y) if s in G["extra_per"]}}
    return label, x, y, F.paired(per[x], per[y], G["group"], G["dom"])


def selection_job(k):
    """Metric of one subset with each group left out: (primary if the ileum donor is among the photos, else colon crypts)."""
    per = G["per"][k]
    P = {d: F.Pooled(per, G["dom"][d], 1) for d in ("he_ileum", "he_colon")}
    out = {}
    for grp in G["groups"] + [None]:
        v = []
        for d in ("he_ileum", "he_colon"):
            w = np.array([float(G["group"][i] != grp) for i in G["dom"][d]])
            if (P[d].n * w).sum() > 0:
                v.append(float(np.mean(P[d].ap(w))))
        out[grp] = float(np.mean(v))
    return k, out


# ------------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--stamp")
    ap.add_argument("--nb", type=int, default=1000)
    a = ap.parse_args()
    st = a.stamp or stamp()
    out = ROOT / CFG["paths"]["results"] / "analysis" / f"validation_{st}"
    out.mkdir(parents=True)
    log = RunLog(out)
    set_status(out, "RUNNING")
    runs = {n: ROOT / CFG["paths"]["runs"] / f"{n}_s0_{st}" for n in CFG["named"]}
    for r in runs.values():
        (r / "eval").mkdir(parents=True)
        set_status(r, "EVALUATING")
    try:
        body(a, st, out, log, runs)
        for d in [out, *runs.values()]:
            set_status(d, "DONE")
        log("done")
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        for d in [out, *runs.values()]:
            set_status(d, "FAILED")
        raise


def body(a, st, out, log, runs):
    ctx = get_context("fork")
    gt = ge.load_gt(ROOT / CFG["paths"]["val_json"])
    ids = sorted(gt.getImgIds())
    G["size"] = {i: (gt.imgs[i]["height"], gt.imgs[i]["width"]) for i in ids}
    G["ann"] = {i: gt.loadAnns(gt.getAnnIds(imgIds=[i])) for i in ids}
    G["group"] = {i: f"{gt.imgs[i]['extra']['set']}/{gt.imgs[i]['extra']['group']}" for i in ids}
    G["groups"] = sorted(set(G["group"].values()))
    G["dom"] = ge.domain_images(gt)
    log(f"{len(ids)} validation photos, {sum(len(v) for v in G['ann'].values())} annotations, {len(G['groups'])} patient / slide groups; rule {RULE}")
    cfg_out = {"task": "prediction-level ensemble (nothing trained on images)", "started": now(), "command": " ".join(sys.argv), "node": os.uname().nodename, "rule": RULE,
               "val_json": CFG["paths"]["val_json"], "val_json_sha256": sha256(ROOT / CFG["paths"]["val_json"]), "members": {}, "code_sha256": code_fingerprint("genest", "ensemble")}
    results, calib, G["off"] = {}, {}, []
    for weights in WEIGHTS:
        t0 = time.time()
        files = member_files(weights)
        names = [f[0] for f in files]
        with ctx.Pool(min(a.workers, len(files))) as pool:
            G["pred"] = dict(pool.map(load_member, [(n, str(p)) for n, _, p in files]))
        for n, title, p in files:
            if "@" not in n:
                cfg_out["members"].setdefault(n, {"title": title, "kind": MEM[n]["kind"], "images": MEM[n]["images"], "run": MEM[n]["run"], "files": {}})
                cfg_out["members"][n]["files"][weights] = {"file": str(p.relative_to(ROOT)), "sha256": sha256(p)}
        G["names"], G["specs"] = names, specs_for(weights, names)
        G["thr"] = {n: {1: float(t["Crypt"]), 2: float(t["Gland"])} for n, t in ((n, json.loads((p.parent / "metrics.json").read_text())["best_f1_threshold"]) for n, _, p in files)}
        G["pools"] = [[k for k, n in enumerate(names) if "@" not in n]]
        for m in CFG["core"]:
            p = [k for k, n in enumerate(names) if n.startswith(m + "@")]
            if p:
                G["pools"].append(p)
        with ctx.Pool(a.workers) as pool:
            G["tgt"] = dict(pool.imap_unordered(stage_targets, ids, chunksize=2))
        jobs = [(k, c, grp) for k in range(len(names)) for c in F.CATS for grp in G["groups"] + [None]]
        with ctx.Pool(a.workers) as pool:
            G["maps"] = dict(pool.imap_unordered(fit_one, jobs, chunksize=8))
        calib[weights] = {n: {F.CLASS[c]: [v.tolist() for v in G["maps"][(k, c, None)]] for c in F.CATS} for k, n in enumerate(names) if n in CFG["core"]}
        log(f"{weights}: {len(names)} prediction files, {len(G['specs'])} ensembles, {len(jobs)} score maps fitted ({time.time() - t0:.0f} s)")
        per = [{} for _ in G["specs"]]
        dets, votes, comp = {}, [], {}
        with ctx.Pool(a.workers) as pool:
            for i, tab, named, vt, cp in pool.imap_unordered(stage_fuse, ids, chunksize=1):
                for k, t in enumerate(tab):
                    for c in F.CATS:
                        per[k][(c, i)] = t[c]
                for n, d in named.items():
                    dets.setdefault(n, {})[i] = d
                votes += [(i, *v) for v in vt]
                for n, (x, y) in cp.items():
                    o = comp.setdefault(n, [0, 0])
                    o[0] += x
                    o[1] += y
        G["per"] = per
        with ctx.Pool(a.workers) as pool:
            met = dict(pool.imap_unordered(spec_metrics, range(len(per)), chunksize=1))
        for k, s in enumerate(G["specs"]):
            results[(weights, s["name"])] = dict(s, metrics=met[k])
        log(f"{weights}: fused and scored ({time.time() - t0:.0f} s); " + "; ".join(f"{n}: H&E crypt {results[(weights, n)]['metrics']['primary']:.4f}" for n in ("six_plain", "six_calibrated")))
        for n, (x, y) in comp.items():
            log(f"{weights}: {n}: {x} outlines voted by 3 or more members, {y} of them in more than one piece")
        # ---- named ensembles: their predictions wait for the official scoring at the end
        for n, by in dets.items():
            base = n.split(",")[0]
            sub = WEIGHTS[weights] if "detections" not in n else "visium_" + {"averaged": "avg", "best": "best", "last": "last"}[weights]
            G.setdefault("off", []).append(((base, sub, weights, n), [d for i in ids for d in by[i]]))
        if weights == "averaged":
            extra(a, out, log, G["specs"], results, votes, ids)
        for k in ("pred", "tgt", "maps"):
            G.pop(k, None)
    # ---- official scoring (genest.evaluation, the same as for every model)
    t0 = time.time()
    with ctx.Pool(min(a.workers, len(G["off"]))) as pool:
        for key, m in pool.imap_unordered(score_official, range(len(G["off"])), chunksize=1):
            base, sub, weights, n = key
            dd = next(d for k, d in G["off"] if k == key)
            e = runs[base] / "eval" / sub
            e.mkdir()
            m["ensemble"] = {"members": results[(weights, n)]["member_names"], "member_weights": weights, "rule": RULE, "min_raw_score": results[(weights, n)]["min_raw"],
                             "calibration": "none (plain average of the members' scores)" if results[(weights, n)]["score"] == "raw" else "isotonic, cross-fitted by patient / slide group (leave one group out)"}
            diff = abs(m["primary"]["value"] - results[(weights, n)]["metrics"]["primary"])
            if diff > 1e-6:
                raise RuntimeError(f"{n} {weights}: official {m['primary']['value']} vs fast {results[(weights, n)]['metrics']['primary']}")
            (e / "predictions_val.json").write_text(json.dumps(dd))
            (e / "metrics.json").write_text(json.dumps(m, indent=1))
            (e / "metrics.md").write_text(ge.markdown(m, f"{runs[base].name}, {sub}"))
            results[(weights, n)]["official"] = m
    log(f"official scoring of {len(G['off'])} ensembles equals the fast tables ({time.time() - t0:.0f} s)")
    # ---- run folders
    for n, r in runs.items():
        c = dict(cfg_out, ensemble=n, score_rule=CFG["named"][n]["score"], members={m: cfg_out["members"][m] for m in CFG[CFG["named"][n]["members"]]})
        (r / "run_config.yaml").write_text(yaml.safe_dump(c, sort_keys=False, allow_unicode=True))
        if CFG["named"][n]["score"] == "cal":
            (r / "calibration_all245.json").write_text(json.dumps({"note": "isotonic maps score -> chance of being right, fitted on ALL 245 validation photos; for new images only. The scores in eval/ use maps "
                                                                   "fitted without the photo's own patient group.", "tie": F.TIE, "maps": {w: {m: calib[w][m] for m in c["members"]} for w in calib}}))
        write_versions(r / "versions.txt", "cpu", modules=("numpy", "scipy", "sklearn", "cv2", "pycocotools"))
        from genest.report import write_summary
        write_summary(r)
        (r / "run.log").write_text((out / "run.log").read_text())
    cfg_out["ensemble_runs"] = {n: str(r.relative_to(ROOT)) for n, r in runs.items()}
    (out / "run_config.yaml").write_text(yaml.safe_dump(cfg_out, sort_keys=False, allow_unicode=True))
    write_versions(out / "versions.txt", "cpu", modules=("numpy", "scipy", "sklearn", "cv2", "pycocotools"))
    write_tables(out, results)
    for n, r in runs.items():
        ensemble_summary(r, n, results)
    (out / "results.json").write_text(json.dumps({f"{w}|{n}": {"members": v["member_names"], "score": v["score"], "iou": v["iou"], "min_raw": v["min_raw"], "kind": v["kind"], "metrics": v["metrics"]}
                                                  for (w, n), v in results.items()}, indent=0))


def extra(a, out, log, specs, results, votes, ids):
    """Averaged weights only: choice of members (nested), paired differences, votes."""
    ctx = get_context("fork")
    G["spec_ix"] = {s["name"]: k for k, s in enumerate(specs)}
    G["extra_per"] = {}
    with open(out / "selection.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scores", "left_out_group", "photos", "chosen_subset", "metric_of_chosen_on_the_other_photos", "metric_of_all_six_on_the_other_photos"])
        for kind, label in (("subset", "plain"), ("subset calibrated", "calibrated")):
            subs = [k for k, s in enumerate(specs) if s["kind"] == kind]
            with ctx.Pool(min(a.workers, len(subs))) as pool:
                sel = dict(pool.imap_unordered(selection_job, subs, chunksize=1))
            pick = {g: max(subs, key=lambda k: sel[k][g]) for g in G["groups"] + [None]}
            nested = {(c, i): G["per"][pick[G["group"][i]]][(c, i)] for c in F.CATS for i in ids}
            name = f"members chosen on other patients ({label})"
            G["extra_per"][name] = nested
            m = F.metrics(nested, G["dom"])
            results[("averaged", name)] = dict(name=name, member_names=[], score=label, iou=RULE["iou_same"], min_raw=0.0, kind="nested", metrics=m)
            six = next(k for k in subs if len(specs[k]["members"]) == 6)
            for g in G["groups"] + [None]:
                wr.writerow([label, "none (all photos, optimistic)" if g is None else g, sum(v == g for v in G["group"].values()), specs[pick[g]]["name"], f"{sel[pick[g]][g]:.4f}", f"{sel[six][g]:.4f}"])
            log(f"choice of members, {label}, with each group left out: {len(set(pick[g] for g in G['groups']))} different subsets in {len(G['groups'])} groups; "
                f"on all photos (optimistic) {specs[pick[None]]['name']} {sel[pick[None]][None]:.4f}; nested result H&E crypt {m['primary']:.4f}")
    core = CFG["core"]
    pairs = []
    for x in ("six_plain", "six_calibrated", "four_transformers_plain", "members chosen on other patients (plain)"):
        for s in core:
            pairs.append((f"{x} - {s}", x, f"single {s}"))
    pairs += [("six_plain - four_transformers_plain", "six_plain", "four_transformers_plain"), ("six_calibrated - four_transformers_calibrated", "six_calibrated", "four_transformers_calibrated"),
              ("six_calibrated - six_plain", "six_calibrated", "six_plain"), ("four_transformers_calibrated - four_transformers_plain", "four_transformers_calibrated", "four_transformers_plain")]
    for s in core:
        pairs.append((f"six_plain - six_plain without {s}", "six_plain", "+".join(m for m in core if m != s)))
    pairs.append(("six_plain - the two CNNs", "six_plain", "maskrcnn+yolo_p00"))
    pairs.append(("four_transformers_plain - three pathology encoders", "four_transformers_plain", "hibou_l+uni+uni2_h"))
    pairs += [(f"uni+{x} - uni", "+".join(sorted(("uni", x), key=core.index)), "single uni") for x in core if x != "uni"]
    pairs += [("cnns - maskrcnn", "maskrcnn+yolo_p00", "single maskrcnn"), ("cnns - yolo_p00", "maskrcnn+yolo_p00", "single yolo_p00")]
    for s in CFG["extras"]:
        pairs.append((f"six_plain + {s} - six_plain", f"six_plain + {s}", "six_plain"))
    pairs.append(("six_plain + all extras - six_plain", "six_plain + all extras", "six_plain"))
    for s in core:
        if MEM[s].get("checkpoints"):
            pairs.append((f"four checkpoints of {s} - {s}", f"four checkpoints of {s}", f"single {s}"))
    with ctx.Pool(min(a.workers, len(pairs))) as pool:
        res = pool.map(paired_job, pairs, chunksize=1)
    with open(out / "paired.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["comparison", "a", "b"] + [f"{k}_{x}" for k in F.METRICS for x in ("diff", "lo", "hi", "group_lo", "group_hi")])
        for label, x, y, d in res:
            wr.writerow([label, x, y] + [f"{v:.5f}" for k in F.METRICS for v in (d[k][0], *d[k][1], *d[k][2])])
    G["paired_res"] = {label: d for label, x, y, d in res}
    log(f"{len(pairs)} paired comparisons written")
    # votes: how often is an object right that k models are confident of?
    with open(out / "votes.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["ensemble", "class", "confident models (score at or above their own best-F1 threshold)", "objects (score >= 0.05)", "right at overlap 0.5", "share right", "mean score"])
        V = {}
        for i, n, c, k, sc, ok in votes:
            V.setdefault((n, F.CLASS[c], k), []).append((ok, sc))
        for key in sorted(V):
            v = V[key]
            wr.writerow([*key, len(v), sum(x[0] for x in v), f"{np.mean([x[0] for x in v]):.3f}", f"{np.mean([x[1] for x in v]):.3f}"])


COLS = ["primary", "crypt_he_ileum", "crypt_he_colon", "crypt_ihc", "gland_he_ileum", "gland_he_colon", "gland_ihc", "overall"]


def write_tables(out, results):
    with open(out / "ensembles.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["weights", "name", "kind", "members", "scores", "overlap", "min_raw"] + COLS + ["crypt50_all", "crypt75_all", "gland50_all", "gland75_all"])
        for key, v in results.items():
            if v["kind"] in ("single", "single extra"):
                continue
            wr.writerow([key[0], key[1], v["kind"], " ".join(v["member_names"]), v["score"], v["iou"], v["min_raw"]] + [f"{v['metrics'][c]:.4f}" for c in COLS]
                        + [f"{v['metrics'][c]:.4f}" for c in ("crypt50_all", "crypt75_all", "gland50_all", "gland75_all")])
    with open(out / "singles.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["weights", "member", "title", "kind"] + COLS + ["crypt50_all", "crypt75_all", "gland50_all", "gland75_all"])
        for key, v in results.items():
            if v["kind"] in ("single", "single extra"):
                m = v["member_names"][0]
                wr.writerow([key[0], m, MEM[m]["title"], MEM[m]["kind"]] + [f"{v['metrics'][c]:.4f}" for c in COLS] + [f"{v['metrics'][c]:.4f}" for c in ("crypt50_all", "crypt75_all", "gland50_all", "gland75_all")])
    pr = G["paired_res"]
    f = lambda d, k="primary": f"{d[k][0]:+.3f} [{d[k][1][0]:+.3f}, {d[k][1][1]:+.3f}]"                            # noqa: E731
    L = ["# Ensembles of the stored validation predictions", "",
         "245 validation photos; members: the six raw-RGB models of `src/models/ensemble/configs/members.yaml`; rule: `src/models/ensemble/fuse.py`. `plain` = the plain average of the members' scores (nothing fitted; the main version); "
         "`calibrated` = scores mapped with maps fitted on other patients only. H&E crypt = mean of ileum and colon, mask AP50:95 (the primary metric). One seed per model; every model was stopped on these 245 photos.", "",
         "## Single models and the named ensembles", "", "| | Weights | H&E crypt | Ileum | Colon | IHC crypt | Gland ileum | Gland colon | Gland IHC | Overall |", "|---|---|---|---|---|---|---|---|---|---|"]
    for w in WEIGHTS:
        names = [f"single {m}" for m in CFG["core"]] + ["four_transformers_plain", "four_transformers_calibrated", "six_plain", "six_calibrated"]
        names += ["six_calibrated, one map for all photos (optimistic)", "members chosen on other patients (plain)", "members chosen on other patients (calibrated)"] if w == "averaged" else []
        for n in names:
            v = results[(w, n)]
            L.append(f"| {MEM[n[7:]]['title'] if n.startswith('single ') else '**' + n + '**'} | {w} | " + " | ".join(f"{v['metrics'][c]:.3f}" for c in COLS) + " |")
    L += ["", "## Paired differences (averaged weights; [95 % over photos])", "", "| Comparison | H&E crypt | same, over patient groups | Ileum | Colon | IHC crypt | Gland ileum | Gland colon | Gland IHC |", "|---|---|---|---|---|---|---|---|---|"]
    for label, d in pr.items():
        L.append(f"| {label} | {f(d)} | [{d['primary'][2][0]:+.3f}, {d['primary'][2][1]:+.3f}] | " + " | ".join(f(d, k) for k in F.METRICS[1:]) + " |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def ensemble_summary(r, n, results):
    """eval/summary.md in words that fit an ensemble (genest.report wrote the tables and summary_table.csv)."""
    mem = CFG[CFG["named"][n]["members"]]
    L = [f"# {r.name}: scored ensembles", "", f"Prediction-level ensemble of {len(mem)} models: " + "; ".join(MEM[m]["title"] for m in mem) + ". "
         + ("Scores: plain average, nothing fitted." if CFG["named"][n]["score"] == "raw" else "Scores: calibrated with maps fitted on other patients only."),
         "`best`, `last`, `avg_members` = the members' best.pt, last.pt or averaged-weights predictions; `visium_*` = the same from detections with score >= 0.05 only. "
         "Not one model: there is no mean of saved checkpoints. The complete tables are in metrics.md of each folder and in summary_table.csv.", "",
         "| Ensemble of | H&E crypt mask AP50:95 [95 %] | Ileum / colon | IHC crypt | Gland ileum / colon / IHC | Overall mask | Thresholds with the best F1 (crypt / gland) |", "|---|---|---|---|---|---|---|"]
    for w, sub in WEIGHTS.items():
        for name, lab in ((n, sub), (n + ", detections >= 0.05", "visium_" + {"averaged": "avg", "best": "best", "last": "last"}[w])):
            v = results[(w, name)]
            m, o = v["metrics"], v["official"]
            L.append(f"| `{lab}` | {o['primary']['value']:.3f} [{o['primary']['ci95'][0]:.3f}, {o['primary']['ci95'][1]:.3f}] | {m['crypt_he_ileum']:.3f} / {m['crypt_he_colon']:.3f} | {m['crypt_ihc']:.3f} | "
                     f"{m['gland_he_ileum']:.3f} / {m['gland_he_colon']:.3f} / {m['gland_ihc']:.3f} | {m['overall']:.3f} | {o['best_f1_threshold']['Crypt']:.2f} / {o['best_f1_threshold']['Gland']:.2f} |")
    (r / "eval" / "summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
