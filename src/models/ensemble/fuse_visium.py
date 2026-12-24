#!/usr/bin/env python
"""The ensemble on the Visium A1 patches, from the STORED predictions of its members (no model is run, no GPU; Visium is
inference only and is not used to fit anything).

  cd Gene_ST;  PYTHONPATH=src:src/models CUDA_VISIBLE_DEVICES= <env spatial python> src/models/ensemble/fuse_visium.py --run runs/ensemble/v3/six_plain_s0_<stamp> [--weights averaged best last]

Members, rule and thresholds come from the ensemble's run folder:
  * the members' detections with score >= 0.05 (what their Visium folders hold);
  * plain ensembles: the members' own scores; calibrated ones: score maps fitted on all 245 validation photos (calibration_all245.json);
  * thresholds = the best-F1 thresholds of the same ensemble on the validation photos, made from detections >= 0.05 as well
    (eval/visium_{avg,best,last}/metrics.json).

Writes results/ensemble/v3/<ensemble>/<averaged|best|last>/<patch set>/ with the files of every other model's
result folder: predictions.json, detections.csv, detections_slide.geojson, detections_merged.csv, detections_slide_merged.geojson,
overlays/, overlays_filled/, overview_filled.jpg, summary.md, run_config.yaml, run.log, versions.txt, STATUS. Three more columns in the
tables: confident_models (how many members give the object at least their own validated best-F1 threshold; on the validation
photos the share of right objects rises with this number, votes.csv), confident_names, seen_by (members with any detection >= 0.05). Existing result folders are never overwritten.
Index: results/ensemble/v3/analysis/visium_A1_20261123/counts.csv, README.md.
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/models/ensemble"), str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
import fuse as F                                                              # noqa: E402
from genest.photo.infer_patches import merge_duplicates, patch_um            # noqa: E402
from genest.runs import RunLog, code_fingerprint, now, set_status, sha256, write_versions   # noqa: E402
from pycocotools import mask as mu                                            # noqa: E402
from yolo.export_visium import read_mapping                                   # noqa: E402
from yolo.infer import CAT_BGR, IMG_EXT, mask_polygon                         # noqa: E402

cv2.setNumThreads(1)                                                          # OpenCV's thread pool does not survive a fork
CFG = yaml.safe_load((ROOT / "src/models/ensemble/configs/members.yaml").read_text())
RULE, MEM = CFG["rule"], CFG["members"]
TAG = "visium_A1_20261123"
sys.path[:0] = [str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
import patch_sets as ps                                                       # noqa: E402

SETS = {k: (v["patches"], v["um"]) for k, v in ps.SETS.items()}                # every Visium patch set (src/benchmark/configs/patch_sets.yaml)
EVAL = {"averaged": "visium_avg", "best": "visium_best", "last": "visium_last"}
G = {}


def one_patch(name):
    """-> detections of the ensemble on one patch (COCO-like, descending score per class)."""
    cv2.setNumThreads(1)
    img = cv2.imread(str(G["inp"] / name), cv2.IMREAD_COLOR)
    H, W = img.shape[:2]
    by = {}
    for k, m in enumerate(G["members"]):
        by[k] = [d for d in G["pred"][m] if d["patch"] == name]
        for d in by[k]:
            if tuple(d["segmentation"]["size"]) != (H, W):
                raise RuntimeError(f"{name}: mask of {m} is {d['segmentation']['size']}, the patch {H} x {W}")
    ph = F.build(H, W, by, min_score=RULE["visium_min_score"])
    q = ph.s.copy()
    if G["maps"] is not None:
        for k, m in enumerate(G["members"]):
            for c in F.CATS:
                sel = (ph.m == k) & (ph.c == c)
                if sel.any():
                    mp = G["maps"][m][F.CLASS[c]]
                    q[sel] = F.apply_map((np.array(mp[0]), np.array(mp[1])), ph.s[sel])
    f = F.fuse(ph, list(range(len(G["members"]))), q, RULE["iou_same"], RULE["keep"], RULE["max_det"], RULE["visium_min_score"])
    out = []
    for c in F.CATS:
        for s, r, b, mem in f[c]:
            conf = [G["members"][int(ph.m[j])] for j in mem if ph.s[j] >= G["thr_m"][G["members"][int(ph.m[j])]][c]]
            out.append({"patch": name, "category_id": c, "score": s, "bbox": [int(v) for v in b], "confident_models": len(conf), "confident_names": conf, "seen_by": len(mem),
                        "segmentation": {"size": [int(H), int(W)], "counts": r["counts"].decode() if isinstance(r["counts"], bytes) else r["counts"]}})
    out.sort(key=lambda d: -d["score"])
    return name, H, W, out


def pictures(out, ens, weights):
    """overlays_filled/ and overview_filled.jpg, drawn by the script every other model's result folder uses (its own process)."""
    if not (out / "overview_filled.jpg").is_file():
        subprocess.run([sys.executable, str(ROOT / "src/benchmark/visium/visium_filled_overlays.py"), str(out), "--raw", str(ROOT / "dataset" / "inference_dataset" / SETS[out.name][0]), "--workers", "12",
                        "--title", f"Ensemble {ens}, {weights} weights"], check=True, stdout=subprocess.DEVNULL)


def one_set(run, ens, weights, pset, workers):
    folder, um0 = SETS[pset]
    out = ROOT / CFG["paths"]["results"] / ens / weights / pset
    if out.exists():
        print(f"exists, kept: {out}")
        pictures(out, ens, weights)
        return out
    tmp = out.with_name(out.name + ".tmp")
    (tmp / "overlays").mkdir(parents=True)
    log = RunLog(tmp)
    set_status(tmp, "RUNNING")
    rc = yaml.safe_load((run / "run_config.yaml").read_text())
    members = list(rc["members"])
    G["members"], G["inp"] = members, (ROOT / "dataset" / "inference_dataset" / folder).resolve()
    cal = rc["score_rule"] == "cal"
    G["maps"] = {m: json.loads((run / "calibration_all245.json").read_text())["maps"][weights][m] for m in members} if cal else None
    tm = {m: json.loads((ROOT / MEM[m]["run"] / MEM[m]["eval"] / MEM[m]["weights"][weights] / "metrics.json").read_text())["best_f1_threshold"] for m in members}
    G["thr_m"] = {m: {1: float(t["Crypt"]), 2: float(t["Gland"])} for m, t in tm.items()}
    thr = {k: float(v) for k, v in json.loads((run / "eval" / EVAL[weights] / "metrics.json").read_text())["best_f1_threshold"].items()}
    src = {m: ROOT / MEM[m]["visium"] / weights / pset for m in members}
    G["pred"] = {}
    for m, d in src.items():
        c = yaml.safe_load((d / "run_config.yaml").read_text())
        if float(c.get("keep_score", 1)) > RULE["visium_min_score"] + 1e-9 or (d / "STATUS").read_text().split()[0] != "DONE":
            raise RuntimeError(f"{d}: keep_score {c.get('keep_score')} or not finished")
        want = ROOT / MEM[m]["run"]
        if Path(c["model_run"]).name != want.name:                          # by name (it holds the time stamp): the run folders were moved, stored paths are older
            raise RuntimeError(f"{d}: made by {c['model_run']}, not {want}")
        G["pred"][m] = json.loads((d / "predictions.json").read_text())
    files = sorted(p.name for p in G["inp"].iterdir() if p.suffix.lower() in IMG_EXT)
    (tmp / "run_config.yaml").write_text(yaml.safe_dump({
        "task": "inference (prediction-level ensemble of stored predictions; no model run)", "started": now(), "command": " ".join(sys.argv), "model_run": str(run), "model": f"ensemble {ens}", "exp": f"ensemble {ens}",
        "members": {m: {"title": MEM[m]["title"], "predictions": str((src[m] / "predictions.json").relative_to(ROOT)), "sha256": sha256(src[m] / "predictions.json")} for m in members},
        "member_weights": weights, "rule": RULE, "input": str(G["inp"]), "n_patches": len(files), "um_per_px": um0, "image_set": "raw", "pixels_from": str(G["inp"]),
        "thresholds_best_f1": thr, "thresholds_note": f"best-F1 thresholds of the same ensemble on the 245 validation photos (eval/{EVAL[weights]})",
        "scores": "calibrated (calibration_all245.json of the run, fitted on all validation photos)" if cal else "plain average of the members' scores", "member_thresholds_for_confident_models": tm, "keep_score": RULE["keep"], "max_det": RULE["max_det"], "code_sha256": code_fingerprint("genest", "ensemble")},
        sort_keys=False, allow_unicode=True))
    write_versions(tmp / "versions.txt", "cpu", modules=("numpy", "scipy", "sklearn", "cv2", "pycocotools"))
    try:
        log(f"ensemble {ens} ({', '.join(members)}), {weights} weights, {len(files)} patches from {G['inp']}; thresholds {thr}")
        with get_context("fork").Pool(min(workers, len(files))) as pool:
            R = {r[0]: r for r in pool.map(one_patch, files, chunksize=1)}
        mapping = read_mapping(G["inp"])
        results, rows, feats, inst, summary = [], [], [], [], []
        both = 0
        for name in files:
            _, H, W, dets = R[name]
            um = patch_um(G["inp"], name, um0)
            fct = um / 0.5
            tol = max(1, int(np.ceil(1 / fct)))                             # one pixel at 0.5 µm/px, as for the single models
            x0, y0, sx, sy = mapping.get(name, (0.0, 0.0, 1.0, 1.0))
            bgr = cv2.imread(str(G["inp"] / name), cv2.IMREAD_COLOR)
            sc = min(1.0, 2000 / max(H, W))
            ov = cv2.resize(bgr, (max(1, round(W * sc)), max(1, round(H * sc))), interpolation=cv2.INTER_AREA)
            n = {1: 0, 2: 0}
            above = {1: [], 2: []}
            for k, d in enumerate(dets):
                results.append(d)
                cls = F.CLASS[d["category_id"]]
                if d["score"] < thr[cls]:
                    continue
                r = F.enc(d["segmentation"])
                above[d["category_id"]].append(r)
                bx, by, bw, bh = d["bbox"]
                m = mu.decode(r)[by:by + bh, bx:bx + bw]
                ys, xs = np.nonzero(m)
                n[d["category_id"]] += 1
                area = int(m.sum())
                cx, cy = bx + float(xs.mean()), by + float(ys.mean())
                iid = f"{Path(name).stem}_{k:04d}"
                row = {"patch": name, "id": iid, "class": cls, "score": round(float(d["score"]), 4), "bbox_x": bx, "bbox_y": by, "bbox_w": bw, "bbox_h": bh, "centroid_x": round(cx, 1), "centroid_y": round(cy, 1),
                       "slide_centroid_x": round(x0 + cx * sx, 1), "slide_centroid_y": round(y0 + cy * sy, 1), "area_px": area, "area_um2": round(area * um * um, 1),
                       "touches_patch_border": int(bx <= tol or by <= tol or bx + bw >= W - tol or by + bh >= H - tol), "confident_models": d["confident_models"], "confident_names": " ".join(d["confident_names"]), "seen_by": d["seen_by"]}
                rows.append(row)
                poly = mask_polygon(m)
                ring = feat = None
                if poly is not None:
                    poly = poly + [bx, by]
                    cv2.polylines(ov, [np.round(poly * sc).astype(np.int32)], True, CAT_BGR[d["category_id"]], 2, cv2.LINE_AA)
                    ring = (poly * [sx, sy] + [x0, y0]).round(1).tolist()
                    feat = {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring + [ring[0]]]},
                            "properties": {"objectType": "detection", "id": iid, "classification": {"name": cls}, "score": float(d["score"]), "patch": name, "area_um2": row["area_um2"], "confident_models": d["confident_models"]}}
                    feats.append(feat)
                inst.append({"row": row, "feat": feat, "ring": ring})
            M = F.iou_matrix(above[1], above[2])
            both += int((M.max(1) >= 0.5).sum()) if M.size else 0
            label = f"{Path(name).stem[:44]}: {n[1]} crypts (>= {thr['Crypt']}), {n[2]} glands (>= {thr['Gland']})"
            (tw, th), b = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(ov, (0, 0), (tw + 10, th + b + 10), (0, 0, 0), -1)
            cv2.putText(ov, label, (5, th + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imwrite(str(tmp / "overlays" / f"{Path(name).stem}.jpg"), ov, [cv2.IMWRITE_JPEG_QUALITY, 90])
            summary.append((name, W, H, um, n[1], n[2], len(dets)))
        merged_rows, merged_feats = merge_duplicates(inst)
        (tmp / "predictions.json").write_text(json.dumps(results))
        for fn, rr in (("detections.csv", rows), ("detections_merged.csv", merged_rows)):
            with open(tmp / fn, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=list(rr[0].keys()) if rr else ["patch"])
                wr.writeheader()
                wr.writerows(rr)
        (tmp / "detections_slide.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
        (tmp / "detections_slide_merged.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": merged_feats}))
        nb = Counter(r["class"] for r in rows)
        na = Counter(r["class"] for r in merged_rows)
        vt = {c: Counter(r["confident_models"] for r in rows if r["class"] == c) for c in ("Crypt", "Gland")}
        L = [f"# Ensemble {ens}, {weights} weights, on {pset}", "", f"Members: {', '.join(MEM[m]['title'] for m in members)}. Thresholds: crypt {thr['Crypt']}, gland {thr['Gland']} (validated). Not scored: these patches have no annotation.", "",
             "| patch | size (px) | µm/px | crypts | glands | fused objects saved |", "|---|---|---|---|---|---|"]
        L += [f"| {a} | {w}x{h} | {um:.4g} | {c1} | {c2} | {nd} |" for a, w, h, um, c1, c2, nd in summary]
        L += [f"| **total, per patch** | | | **{nb['Crypt']}** | **{nb['Gland']}** | |", f"| **total, duplicates from overlapping patches removed** | | | **{na['Crypt']}** | **{na['Gland']}** | |", "",
              f"- Objects above the threshold by the number of confident models (own validated threshold reached): crypts {dict(sorted(vt['Crypt'].items()))}, glands {dict(sorted(vt['Gland'].items()))} (of {len(members)} models).",
              f"- Crypts above the threshold that lie on a gland above the threshold (overlap 0.5 or more; both kept): {both}."]
        (tmp / "summary.md").write_text("\n".join(L) + "\n")
        set_status(tmp, "DONE")
        log(f"done: {nb['Crypt']} crypts, {nb['Gland']} glands above the thresholds; {na['Crypt']} and {na['Gland']} after removing duplicates; by votes {vt}")
    except BaseException:
        log("FAILED\n" + traceback.format_exc())
        set_status(tmp, "FAILED")
        raise
    tmp.rename(out)
    pictures(out, ens, weights)
    return out


def index(root):
    rows = []
    for d in sorted(root.glob("*/*/*")):
        if d.parts[-2] not in EVAL or not (d / "detections.csv").is_file():
            continue
        n = lambda f, c: sum(r["class"] == c for r in csv.DictReader(open(d / f)))                                  # noqa: E731
        rows.append(dict(ensemble=d.parts[-3], weights=d.parts[-2], patch_set=d.parts[-1], crypts=n("detections.csv", "Crypt"), glands=n("detections.csv", "Gland"),
                         merged_crypts=n("detections_merged.csv", "Crypt"), merged_glands=n("detections_merged.csv", "Gland"), folder=str(d.relative_to(ROOT))))
    base = root / "analysis" / TAG
    base.mkdir(parents=True, exist_ok=True)
    with open(base / "counts.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    L = ["# Ensembles on the Visium A1 patches", "", "Made from the stored predictions of the single models (`results/<family>/v3/<model>/<weights>/<patch set>/`); no model was run, nothing was fitted on Visium. "
         "Code: `src/models/ensemble/fuse_visium.py`; the ensembles and their scores: `runs/ensemble/v3/`. Look at `overlays_filled/` (crypt yellow, gland cyan) and `overview_filled.jpg`. Not scored: no annotation. "
         "The tables have three columns more than the single models' tables: `confident_models` (how many members reach their own validated threshold for the object), `confident_names`, `seen_by`.", "",
         "| Ensemble | Weights | Patch set | Crypts | Glands | Crypts, duplicates removed | Glands, duplicates removed |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['ensemble']} | {r['weights']} | {r['patch_set']} | {r['crypts']} | {r['glands']} | {r['merged_crypts']} | {r['merged_glands']} |" for r in rows]
    (base / "README.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--weights", nargs="+", default=["averaged", "best", "last"])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    t0 = time.time()
    for r in a.run:
        run = (ROOT / r).resolve() if not os.path.isabs(r) else Path(r).resolve()
        ens = yaml.safe_load((run / "run_config.yaml").read_text())["ensemble"]
        for w in a.weights:
            for s in a.sets:
                print(one_set(run, ens, w, s, a.workers), f"{time.time() - t0:.0f} s", flush=True)
    index(ROOT / CFG["paths"]["results"])


if __name__ == "__main__":
    main()
