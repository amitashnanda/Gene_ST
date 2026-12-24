#!/usr/bin/env python
"""Summary of one pipeline call (scripts/pipeline.sh): every arm's scores, the paired difference dino - coco, SAM.

  cd Gene_ST;  /path/to/envs/bench_yolo26/bin/python src/models/dino_yolo_sam/summarize.py \\
        --tag NAME --out results/dino_yolo_sam/v3/pipeline_NAME.md [--distill-run RUN] TRAIN_RUN [TRAIN_RUN ...]

Reads only what the runs wrote (run_config.yaml, summary.json, eval/, eval_sam/). CPU only.

Reporting rule of the project, the same for every model:
  * headline of a run = the MEAN OF ITS SAVED CHECKPOINTS from epoch train.avg_first_epoch (20) on: it needs no choice
    of an epoch on the validation photos; best.pt and the file with the saved checkpoints averaged stand beside it
    (a short test run records its own first epoch in run_config.yaml; the table names the epoch it used);
  * mask and box numbers, and the overall numbers (all validation photos, mean of the two classes).
The paired difference dino - coco uses genest.evaluation.paired_bootstrap: the same resamples of the validation photos
for both arms; an arm = the mean over its files (all saved checkpoints of all its seeds for the headline, one file per
seed for best.pt and for the averaged file). Writes the markdown file and a .json next to it; prints the markdown.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path[:0] = [str(Path(__file__).resolve().parents[0] / "core"), str(Path(__file__).resolve().parents[0])]
from common import load_config, md_table, now, run_first_epoch, val_all  # noqa: E402

CFG = load_config()
DOM = ("he_ileum", "he_colon", "ihc")
PRIM, OMASK, OBOX = ("mask", "AP", "he", "Crypt"), ("mask", "AP", "all", "mean"), ("box", "AP", "all", "mean")


def f3(v):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


def trio(f, kind, cls):
    return " / ".join(f3(f.get((kind, "AP", d, cls))) for d in DOM)


def load_run(r):
    """Everything the summary needs of one training run: its scored files (plain model), flattened."""
    from genest.report import flatten, scored_files
    r = Path(r).resolve()
    rc = yaml.safe_load((r / "run_config.yaml").read_text())
    s = json.loads((r / "summary.json").read_text()) if (r / "summary.json").is_file() else {}
    files = scored_files(r)                                    # {name: (epoch, metrics)} of <run>/eval/*/metrics.json
    flat = {n: flatten(m) for n, (_, m) in files.items()}
    epoch = {n: e for n, (e, _) in files.items()}
    first = run_first_epoch(CFG, r)
    ck = sorted((n for n in files if n.startswith("epoch") and epoch[n] is not None and epoch[n] >= first), key=lambda n: epoch[n])
    avg = sorted(n for n in files if n.startswith("avg"))
    keys = sorted({k for n in ck for k in flat[n]})
    x = {"dir": r, "name": r.name, "init": rc["init"], "seed": rc["ultralytics_args"]["seed"],
         "epochs": rc["ultralytics_args"]["epochs"], "val_set": rc["val_set"],
         "status": (r / "STATUS").read_text().split()[0] if (r / "STATUS").is_file() else "?",
         "best_epoch": s.get("best_epoch"), "epochs_run": s.get("epochs_run"), "hours": s.get("train_hours"),
         "flat": flat, "epoch": epoch, "first": first, "checkpoints": ck, "avg": avg[-1] if avg else None,
         "mean": {k: float(np.mean([flat[n].get(k, float("nan")) for n in ck])) for k in keys} if ck else {},
         "ci": {n: (m.get("primary") or {}).get("ci95") for n, (_, m) in files.items()}, "sam": None}
    sf = r / "eval_sam" / "summary.json"
    if sf.is_file():
        x["sam"] = json.loads(sf.read_text()).get("best")
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--distill-run")
    ap.add_argument("--nb", type=int, default=1000)
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    R = sorted((load_run(r) for r in a.runs), key=lambda x: (x["seed"], x["init"]))
    P = CFG["protocol"]
    md = [f"# dino_yolo_sam pipeline `{a.tag}` (version {CFG['version']})", "",
          f"Written {now()}. Scores: the project's evaluator on the {P['val_images']} validation photos of protocol {P['name']} "
          "(masks in the 0.5 µm/px frame, as for every other model); mask AP50:95 unless said otherwise; primary = H&E crypt "
          "(mean of ileum and colon); overall = all validation photos, mean of the two classes. In this pipeline the "
          "segmentation labels are IHC only, so the H&E scores measure transfer to a stain without labels.", ""]
    firsts = sorted({x["first"] for x in R}) or [int(CFG["train"]["avg_first_epoch"])]
    FIRST = " / ".join(map(str, firsts))                       # one number unless the runs were made with different ones
    out = {"tag": a.tag, "created": now(), "version": CFG["version"], "protocol": dict(P), "first_epoch": firsts, "runs": [], "paired": {}}
    if a.distill_run:
        d = Path(a.distill_run).resolve()
        rc = yaml.safe_load((d / "run_config.yaml").read_text()) if (d / "run_config.yaml").is_file() else {}
        s = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
        loss, lc = s.get("train_loss") or {}, s.get("load_check") or {}
        md += ["## Distillation", "",
               f"- Run: `{d}` (STATUS {(d / 'STATUS').read_text().split()[0] if (d / 'STATUS').is_file() else '?'})",
               f"- Pool: `{(rc.get('settings') or {}).get('pool')}`, {rc.get('images')} images; {(rc.get('settings') or {}).get('epochs')} "
               f"epochs, about {rc.get('steps')} updates; global batch {(rc.get('settings') or {}).get('batch_size')} on "
               f"{(rc.get('settings') or {}).get('devices')} GPUs",
               f"- Training loss: first {f3(loss.get('first'))}, last {f3(loss.get('last'))}",
               f"- Load check: {'OK' if lc.get('ok') else 'PROBLEM'} (backbone tensors changed vs COCO: "
               f"{lc.get('backbone_changed_vs_coco')}/{lc.get('backbone_tensors')}; neck and head still COCO: "
               f"{lc.get('other_equal_to_coco')}/{lc.get('other_tensors')})", ""]
        out["distill"] = {"run": str(d), "settings": rc.get("settings"), "train_loss": loss, "load_check_ok": lc.get("ok")}
    rows = []
    for x in R:
        b, la = x["flat"].get("best") or {}, x["flat"].get("last") or {}
        av = x["flat"].get(x["avg"]) if x["avg"] else {}
        ci = x["ci"].get("best") or [None, None]
        n_ck = len(x["checkpoints"])
        span = f"{n_ck} files, epochs {x['epoch'][x['checkpoints'][0]]} to {x['epoch'][x['checkpoints'][-1]]}" if n_ck else "no saved file yet"
        rows.append({"Arm": x["init"], "Seed": x["seed"], "Status": x["status"],
                     "Epochs run (best)": f"{x['epochs_run']} ({x['best_epoch']})",
                     f"**Primary: mean of saved checkpoints** (from epoch {FIRST})": f"**{f3(x['mean'].get(PRIM))}** ({span})",
                     "Primary: best.pt [95 % CI]": f"{f3(b.get(PRIM))} [{f3(ci[0])}, {f3(ci[1])}]",
                     "Primary: averaged file": f3(av.get(PRIM)) if av else "–",
                     "Primary: last.pt": f3(la.get(PRIM)),
                     "Overall mask / box (checkpoint mean)": f"{f3(x['mean'].get(OMASK))} / {f3(x['mean'].get(OBOX))}",
                     "Crypt ileum / colon / IHC (checkpoint mean)": trio(x["mean"], "mask", "Crypt"),
                     "Gland ileum / colon / IHC (checkpoint mean)": trio(x["mean"], "mask", "Gland"),
                     "Run folder": f"`{x['name']}`"})
        out["runs"].append({"run": str(x["dir"]), "init": x["init"], "seed": x["seed"], "status": x["status"],
                            "checkpoints": x["checkpoints"], "averaged_file": x["avg"],
                            "primary": {"checkpoint_mean": x["mean"].get(PRIM), "best": b.get(PRIM), "averaged": av.get(PRIM) if av else None,
                                        "last": la.get(PRIM)},
                            "overall_mask": {"checkpoint_mean": x["mean"].get(OMASK), "best": b.get(OMASK)},
                            "overall_box": {"checkpoint_mean": x["mean"].get(OBOX), "best": b.get(OBOX)}})
    if rows:
        md += ["## Arms", "", md_table(rows, list(rows[0].keys())), "",
               f"The mean of the saved checkpoints needs no choice of an epoch. `best.pt` is chosen by Ultralytics on the "
               f"training-time validation images (`{R[0]['val_set']}`) by box + mask mAP50:95, which is not the H&E crypt "
               "score. Every number of every scored file, mask and box: `<run>/eval/summary.md`.", ""]
    # paired difference dino - coco on the same validation photos, over the seeds both arms have
    seeds = sorted(set(x["seed"] for x in R if x["init"] == "dino") & set(x["seed"] for x in R if x["init"] == "coco"))
    if seeds:
        from genest.evaluation import load_gt, paired_bootstrap
        gt = load_gt(CFG["paths"]["val_coco"])
        sel = {"Mean of saved checkpoints": lambda x: x["checkpoints"], "`best.pt`": lambda x: ["best"] if "best" in x["flat"] else [],
               "Averaged file": lambda x: [x["avg"]] if x["avg"] else []}
        prow = []
        for label, pick in sel.items():
            dets, n_files = {}, {}
            for init in ("coco", "dino"):
                fs = [x["dir"] / "eval" / n / "predictions_val.json" for x in R if x["init"] == init and x["seed"] in seeds for n in pick(x)]
                per_seed = [len(pick(x)) for x in R if x["init"] == init and x["seed"] in seeds]
                if not fs or min(per_seed) == 0 or not all(f.is_file() for f in fs):
                    dets = None
                    break
                dets[init], n_files[init] = [json.loads(f.read_text()) for f in fs], len(fs)
            if not dets:
                continue
            res = paired_bootstrap(gt, dets, nb=a.nb, seed=0)
            out["paired"][label] = {"files": n_files}
            for k in ["primary"] + [f"{c}_{d}" for c in ("crypt", "gland") for d in DOM]:
                if k not in res["point"]["dino"]:
                    continue
                di = res["draws"]["image"]["dino"][k] - res["draws"]["image"]["coco"][k]
                lo, hi = (float(v) for v in np.nanpercentile(di, [2.5, 97.5]))
                diff = res["point"]["dino"][k] - res["point"]["coco"][k]
                out["paired"][label][k] = {"coco": res["point"]["coco"][k], "dino": res["point"]["dino"][k], "diff": diff, "ci95": [lo, hi]}
                prow.append({"Files": f"{label} ({n_files['coco']} coco, {n_files['dino']} dino)", "Metric": k,
                             "coco": f3(res["point"]["coco"][k]), "dino": f3(res["point"]["dino"][k]),
                             "dino − coco": f"{diff:+.3f}", "95 % CI (paired, photos)": f"[{lo:+.3f}, {hi:+.3f}]"})
        if prow:
            md += [f"## Paired difference dino − coco (seeds {', '.join(map(str, seeds))}; {a.nb} paired bootstrap draws)", "",
                   md_table(prow, list(prow[0].keys())), "",
                   "The first block is the headline. A difference counts only if its interval excludes 0; single seeds of the "
                   "same arm differ by about ±0.02.", ""]
    srow = []
    for x in R:
        if not x["sam"]:
            continue
        for key, h in x["sam"].items():
            srow.append({"Arm": x["init"], "Seed": x["seed"],
                         "Masks": {"yolo": "YOLO", "yolo_sam": f"YOLO + SAM (IoU ≥ {CFG['sam']['accept_iou']})"}.get(key, "YOLO + SAM (IoU ≥ " + key.replace("sam_iou", "") + ")"),
                         "Primary": f3(h.get("primary_crypt_he_AP")),
                         "Crypt AP ileum / colon / IHC": " / ".join(f3(h.get(f"crypt_mask_AP_{d}")) for d in DOM),
                         "Gland AP ileum / colon / IHC": " / ".join(f3(h.get(f"gland_mask_AP_{d}")) for d in DOM)})
    if srow:
        md += ["## SAM refinement of `best.pt` (same detections, with and without SAM)", "", md_table(srow, list(srow[0].keys())), "",
               "Counts of SAM masks used: `<run>/eval_sam/best/sam_vs_yolo.md`.", ""]
    o = Path(a.out)
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text("\n".join(md) + "\n")
    o.with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))
    print("\n".join(md))
    print(f"written: {o} (list of validation photos: {val_all(CFG)})")


if __name__ == "__main__":
    main()
