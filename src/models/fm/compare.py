#!/usr/bin/env python
"""Paired comparison of runs on the 245 validation photos of protocol v3: foundation-model runs against
YOLO runs or against each other, image by image, with the project's paired bootstrap (genest.evaluation.paired_bootstrap:
the same resamples of the validation images for every arm). CPU only.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/models/fm/compare.py --ref "YOLO raw RGB=runs/yolo/v3/P00_s0_<stamp>" \\
        --arm "Hibou-L two scales + Mask2Former=runs/fm/v3/<encoder>/<run folder>" [--arm NAME=run ...] [--weights best] --name NAME

Every run folder must hold eval/<weights>/predictions_val.json (written by yolo/evaluate.py and by evaluate.py: COCO
results with RLE masks in the 0.5 µm/px frame of dataset/derived/v3/raw_0.5um/coco/val.json). Several runs of one arm
(seeds) are given as NAME=run1,run2 and averaged per draw. Differences are arm minus reference; intervals are the
2.5-97.5 % range of the paired draws, over images and, where a domain has at least 5 groups, over groups (patients,
slides, donors). Writes results/fm/v3/compare/<name>.md and .json.

Chosen weights files instead of one --weights for all: an item may be  run:weights  or  run:weights1+weights2+...  ; every named file then counts as one run of
the arm and the arm is their mean per draw, e.g. the mean of the saved checkpoints, which needs no selection:
  --ref "YOLO raw RGB, checkpoints=runs/yolo/v3/P00_s0_<stamp>:epoch20+epoch30+epoch40" --arm "FM=runs/fm/v3/<encoder>/<run>:epoch_020+epoch_030"
Another scoring folder of a run than eval/ (YOLO scored with NMS overlap 0.7: eval_iou0.7):  run@eval_iou0.7:best
--box-nms 0.5: the same duplicate removal for every arm before scoring. The YOLO predictions were made with Ultralytics'
prediction default (class-aware box NMS, IoU 0.5; src/models/yolo/predict.py passes no iou), the foundation-model predictions
with none. With this option the stored boxes of every arm go through that NMS (it changes YOLO files hardly at all).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))                  # common, data, encoders, stitch, model, engine
from common import load_config, md_table, now  # noqa: E402
from engine import gt_file
from genest import evaluation as ge

CFG = load_config()
METRICS = ("primary", "crypt_he_ileum", "crypt_he_colon", "crypt_ihc", "gland_he_ileum", "gland_he_colon", "gland_ihc")
LABEL = {"primary": "Primary: H&E crypt (mean of ileum and colon)", "crypt_he_ileum": "Crypt, H&E ileum", "crypt_he_colon": "Crypt, H&E colon",
         "crypt_ihc": "Crypt, IHC", "gland_he_ileum": "Gland, H&E ileum", "gland_he_colon": "Gland, H&E colon", "gland_ihc": "Gland, IHC"}


def parse(s):
    """NAME=item[,item...] -> (name, [(run folder, weights name or None, scoring folder), ...]);
    item = run | run:weights[+weights...] | run@scoring_folder[:weights[+weights...]]  (scoring folder: eval by default)."""
    name, _, paths = s.partition("=")
    if not paths:
        raise SystemExit(f"--ref / --arm must be NAME=run[,run...]: {s!r}")
    items = []
    for it in paths.split(","):
        if not it:
            continue
        r, sep, ws = it.rpartition(":")
        if not (sep and ws and "/" not in ws):
            r, ws = it, ""
        run, at, ev = r.rpartition("@")
        if not (at and ev and "/" not in ev):
            run, ev = r, "eval"
        items += [(Path(run).resolve(), w or None, ev) for w in (ws.split("+") if ws else [""])]
    return name.strip(), items


def box_nms(dets, thr):
    """Class-aware greedy box NMS per image on the stored boxes (a box is dropped if its IoU with a kept, higher-scored
    box of the same class exceeds thr): the duplicate removal of Ultralytics' predictor."""
    by = {}
    for d in dets:
        by.setdefault((d["image_id"], d["category_id"]), []).append(d)
    out = []
    for ds in by.values():
        ds = sorted(ds, key=lambda d: -d["score"])
        b = np.asarray([d["bbox"] for d in ds], np.float64)
        x1, y1, x2, y2, area = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3], b[:, 2] * b[:, 3]
        keep = []
        for i in range(len(ds)):
            if keep:
                k = np.asarray(keep)
                inter = (np.clip(np.minimum(x2[i], x2[k]) - np.maximum(x1[i], x1[k]), 0, None)
                         * np.clip(np.minimum(y2[i], y2[k]) - np.maximum(y1[i], y1[k]), 0, None))
                if (inter / (area[i] + area[k] - inter + 1e-9) > thr).any():
                    continue
            keep.append(i)
        out += [ds[i] for i in keep]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--weights", default="best", help="scored weights of every run (best, last, epochN / epoch_0NN); or NAME:weights pairs via --weights-of")
    ap.add_argument("--weights-of", action="append", default=[], help="NAME=weights for one arm, if it differs from --weights")
    ap.add_argument("--box-nms", type=float, help="apply this class-aware box NMS (IoU) to every arm's predictions before scoring, e.g. 0.5")
    ap.add_argument("--nb", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    ref, ref_runs = parse(a.ref)
    arms = {ref: ref_runs, **dict(parse(x) for x in a.arm)}
    wof = dict(x.split("=", 1) for x in a.weights_of)
    gt_path = gt_file(CFG, "val")
    gt = ge.load_gt(gt_path)
    n_img = len(gt.getImgIds())
    runs, used, removed = {}, {}, {}
    for name, paths in arms.items():
        runs[name], used[name], removed[name] = [], [], []
        for r, w, ev in paths:
            f = r / ev / (w or wof.get(name, a.weights)) / "predictions_val.json"
            if not f.is_file():
                raise SystemExit(f"{f} is missing: score the run first")
            dets = json.loads(f.read_text())
            if not {d["image_id"] for d in dets} <= set(gt.getImgIds()):
                raise SystemExit(f"{f}: image ids are not those of {gt_path}")
            if a.box_nms:
                n0 = len(dets)
                dets = box_nms(dets, a.box_nms)
                removed[name].append(round(1 - len(dets) / max(1, n0), 4))
            runs[name].append(dets)
            used[name].append(str(f))
    res = ge.paired_bootstrap(gt, runs, nb=a.nb, seed=a.seed)
    ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]  # noqa: E731
    table, rows = {}, []
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    for name in runs:
        table[name] = {}
        for k in METRICS:
            if k not in res["point"][name]:
                continue
            row = {"value": res["point"][name][k]}
            if name != ref:
                row["diff"] = res["point"][name][k] - res["point"][ref][k]
                row["ci_image"] = ci(res["draws"]["image"][name][k] - res["draws"]["image"][ref][k])
                g = res["draws"]["group"][name].get(k)
                row["ci_group"] = ci(g - res["draws"]["group"][ref][k]) if g is not None and len(g) else None
                row["share_of_draws_above_0"] = float((res["draws"]["image"][name][k] - res["draws"]["image"][ref][k] > 0).mean())
            table[name][k] = row
            rows.append({"Arm": name, "Metric (mask AP50:95)": LABEL[k], "Value": f3(row["value"]),
                         f"Difference to {ref}": f"{row['diff']:+.3f}" if "diff" in row else "",
                         "95 % interval (images)": f"[{row['ci_image'][0]:+.3f}, {row['ci_image'][1]:+.3f}]" if "diff" in row else "",
                         "95 % interval (groups)": (f"[{row['ci_group'][0]:+.3f}, {row['ci_group'][1]:+.3f}]" if row.get("ci_group") else "–") if "diff" in row else ""})
    out = Path(CFG["paths"]["results"]) / "compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.json").write_text(json.dumps({"created": now(), "reference": ref, "weights": a.weights, "weights_of": wof, "files": used, "validation_photos": n_img,
                                                    "n_seeds": res["n_seeds"], "n_groups": res["n_groups"], "nb": a.nb, "box_nms": a.box_nms,
                                                    "share_of_predictions_removed_by_box_nms": removed if a.box_nms else None, "table": table}, indent=1))
    md = (f"# Paired comparison against {ref} ({now()})\n\n{n_img} validation photos of protocol v3; {a.nb} paired bootstrap draws (the same resamples for every arm); "
          f"scored files per arm: {res['n_seeds']} (an arm with several files is their mean); groups per domain: {res['n_groups']}. Differences are arm minus {ref}."
          + (f" Before scoring, every arm's predictions went through the same class-aware box NMS at IoU {a.box_nms} "
             f"(share of predictions removed, mean per arm: " + ", ".join(f"{n} {np.mean(v):.0%}" for n, v in removed.items()) + ")." if a.box_nms else "")
          + "\n\n" + md_table(rows, list(rows[0])) + "\n\n"
          + "Files:\n" + "\n".join(f"- {n}: " + ", ".join(f"`{p}`" for p in ps) for n, ps in used.items()) + "\n")
    (out / f"{a.name}.md").write_text(md)
    print(md)
    print(f"written: {out / (a.name + '.md')}")


if __name__ == "__main__":
    main()
