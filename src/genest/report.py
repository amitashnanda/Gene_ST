#!/usr/bin/env python
"""Summary of every scored weights file of one run (YOLO or foundation model): mask AND box AP for every class and domain,
the overall numbers, and the headline rows. Reads <run>/eval/<weights>/metrics.json only: no GPU, no new predictions.

  cd Gene_ST;  PYTHONPATH=src:src/models python -m genest.report --run runs/yolo/v3/<run> [--run runs/fm/v3/<encoder>/<run> ...]

Writes <run>/eval/summary.md and <run>/eval/summary_table.csv (every number, one row per scored file).

Reporting rule:
  * Headline = the MEAN OF THE SAVED CHECKPOINTS from epoch 20 on (the periodic files, every 10th epoch): it needs no
    selection on the validation photos. best.pt is shown beside it. best.pt is the epoch with the highest pooled
    box + mask mAP50:95 over all validation photos, which is not the H&E crypt metric; for YOLO its H&E crypt score is
    close to a random draw from the run's checkpoints. The highest file on the primary metric is shown too; it is
    optimistic (chosen on the reported photos).
  * Every table gives mask and box numbers and the overall numbers (all validation photos, mean of the two classes).
Box AP of a model without a box output (Mask2Former) uses the tight box around each predicted mask.
"""
import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np

DOMAINS = ("he_ileum", "he_colon", "ihc")
DOM_LABEL = {"all": "all photos", "he_ileum": "H&E ileum", "he_colon": "H&E colon", "ihc": "IHC"}
KINDS = ("mask", "box")
APS = ("AP", "AP50", "AP75")
FIRST_EPOCH = 20                     # saved checkpoints from this epoch on enter the headline mean


def flatten(m):
    """metrics.json -> {(kind, ap, domain, class): value}; class 'mean' = mean of the two classes; domain 'he' with class
    'Crypt' = mean of H&E ileum and H&E colon (for mask / AP this is the primary metric)."""
    out = {}
    for kind in KINDS:
        for a in APS:
            for d, r in m["domains"].items():
                vals = []
                for c, v in r["classes"].items():
                    x = v.get(kind, {}).get(a)
                    out[(kind, a, d, c)] = float("nan") if x is None else float(x)
                    vals.append(out[(kind, a, d, c)])
                out[(kind, a, d, "mean")] = float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")
            he = [out.get((kind, a, d, "Crypt"), float("nan")) for d in ("he_ileum", "he_colon")]
            out[(kind, a, "he", "Crypt")] = float(np.mean(he)) if np.isfinite(he).all() else float("nan")
    return out


def scored_files(run_dir, eval_dir="eval"):
    """{weights name: (epoch or None, metrics dict)} of everything scored in <run>/<eval_dir>."""
    run_dir = Path(run_dir)
    sj = run_dir / "summary.json"                                       # YOLO runs: epochs of best and last
    s = json.loads(sj.read_text()) if sj.is_file() else {}
    out = {}
    for mf in sorted((run_dir / eval_dir).glob("*/metrics.json")):
        name = mf.parent.name
        m = json.loads(mf.read_text())
        w = m.get("weights")
        k = re.fullmatch(r"epoch(_?)(\d+)", name)
        if isinstance(w, dict) and "epoch" in w:                        # foundation-model run: epoch as counted (1, 2, ...);
            ep = None if w["epoch"] is None else int(w["epoch"])         # None = an averaged file (src/models/fm/average_checkpoints.py)
        elif k:                                                         # Ultralytics epochN.pt holds epoch N + 1
            ep = int(k.group(2)) + (0 if k.group(1) else 1)
        else:
            ep = {"best": s.get("best_epoch"), "last": s.get("epochs_run")}.get(name)
        out[name] = (ep, m)
    return out


def _f(v):
    return "–" if v is None or not np.isfinite(v) else f"{v:.3f}"


def _table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def write_summary(run_dir, first_epoch=FIRST_EPOCH, eval_dir="eval"):
    """eval_dir: the scoring folder inside the run ('eval'; 'eval_iou0.7' = YOLO scored with NMS overlap 0.7)."""
    run_dir = Path(run_dir).resolve()
    files = scored_files(run_dir, eval_dir)
    if not files:
        return None
    flat = {n: flatten(m) for n, (_, m) in files.items()}
    epoch = {n: e for n, (e, _) in files.items()}
    order = sorted(files, key=lambda n: (epoch[n] is None, epoch[n] or 0, n))
    periodic = [n for n in order if n.startswith("epoch") and epoch[n] is not None and epoch[n] >= first_epoch]
    keys = sorted({k for f in flat.values() for k in f})
    mean = {k: float(np.mean([flat[n].get(k, float("nan")) for n in periodic])) for k in keys} if periodic else None
    prim = ("mask", "AP", "he", "Crypt")
    trained = [n for n in order if not n.startswith("avg")] or order            # the files training wrote; an averaged file is not a choice among them
    top = max(trained, key=lambda n: flat[n].get(prim, float("-inf")) if np.isfinite(flat[n].get(prim, float("nan"))) else float("-inf"))

    def trio(f, kind, a, cls):
        return " / ".join(_f(f.get((kind, a, d, cls))) for d in DOMAINS)

    def head_row(label, f):
        return [label, _f(f.get(prim)), _f(f.get(("box", "AP", "he", "Crypt"))), _f(f.get(("mask", "AP", "all", "mean"))),
                _f(f.get(("box", "AP", "all", "mean"))), trio(f, "mask", "AP", "Crypt"), trio(f, "mask", "AP", "Gland")]

    hrows = []
    if mean:
        hrows.append(head_row(f"**Mean of the saved checkpoints** ({len(periodic)} files, epochs {epoch[periodic[0]]} to {epoch[periodic[-1]]})", mean))
    for n, label in (("best", "`best.pt`"), ("last", "`last.pt`")):
        if n in flat:
            hrows.append(head_row(f"{label} (epoch {epoch[n]})", flat[n]))
    hrows.append(head_row(f"Highest of the files training wrote, on the primary metric: `{top}` (epoch {epoch[top]}); optimistic", flat[top]))
    for n in order:
        if n.startswith("avg"):                                         # yolo/average_checkpoints.py
            hrows.append(head_row(f"One file with the weights of the saved checkpoints averaged: `{n}`", flat[n]))
    nms = sorted({str(m.get("nms_iou")) for _, m in files.values() if m.get("nms_iou") is not None})
    md = [f"# {run_dir.name}: scored weights" + ("" if eval_dir == "eval" else f", `{eval_dir}/`") + f" ({time.strftime('%Y-%m-%d %H:%M:%S')})", "",
          f"{len(files)} scored files on the validation photos (`{eval_dir}/<weights>/metrics.json`)"
          + (f"; duplicate removal of the predictor at box IoU {', '.join(nms)}" if nms else "") + ". Mask and box AP50:95 unless said otherwise. "
          "**Overall** = all validation photos, mean of the two classes. H&E crypt = mean of ileum and colon; for masks this is the primary metric. "
          "Box AP of a model without a box output uses the tight box around each predicted mask.", "",
          "## Headline", "",
          f"The mean of the saved checkpoints (every 10th epoch from epoch {first_epoch} on) needs no selection on the validation photos. "
          "`best.pt` is the epoch with the highest pooled box + mask score, not the highest H&E crypt score.", "",
          _table(["", "Primary: H&E crypt mask", "H&E crypt box", "Overall mask", "Overall box", "Crypt mask ileum / colon / IHC", "Gland mask ileum / colon / IHC"], hrows), "",
          "## Every scored file, AP50:95", "",
          _table(["Weights", "Epoch", "Primary: H&E crypt mask [95 % CI]", "H&E crypt box", "Crypt mask ileum / colon / IHC", "Crypt box ileum / colon / IHC",
                  "Gland mask ileum / colon / IHC", "Gland box ileum / colon / IHC", "Overall mask", "Overall box"],
                 [[n, str(epoch[n]) if epoch[n] is not None else "", _f(flat[n].get(prim))
                   + (f" [{_f(files[n][1]['primary']['ci95'][0])}, {_f(files[n][1]['primary']['ci95'][1])}]" if "primary" in files[n][1] else ""),
                   _f(flat[n].get(("box", "AP", "he", "Crypt"))), trio(flat[n], "mask", "AP", "Crypt"), trio(flat[n], "box", "AP", "Crypt"),
                   trio(flat[n], "mask", "AP", "Gland"), trio(flat[n], "box", "AP", "Gland"),
                   _f(flat[n].get(("mask", "AP", "all", "mean"))), _f(flat[n].get(("box", "AP", "all", "mean")))] for n in order]), "",
          "## Every scored file, AP50 / AP75", "",
          _table(["Weights", "Epoch", "H&E crypt mask", "H&E crypt box", "Overall mask", "Overall box"],
                 [[n, str(epoch[n]) if epoch[n] is not None else ""]
                  + [f"{_f(flat[n].get((k, 'AP50', d, c)))} / {_f(flat[n].get((k, 'AP75', d, c)))}"
                     for k, d, c in (("mask", "he", "Crypt"), ("box", "he", "Crypt"), ("mask", "all", "mean"), ("box", "all", "mean"))] for n in order]), ""]

    def full(title, f):
        rows = [["H&E crypt, mean of ileum and colon"] + [" / ".join(_f(f.get((k, a, "he", "Crypt"))) for a in APS) for k in KINDS]]
        for c in ("Crypt", "Gland"):
            for d in DOMAINS + ("all",):
                rows.append([f"{DOM_LABEL[d]}, {c.lower()}"] + [" / ".join(_f(f.get((k, a, d, c))) for a in APS) for k in KINDS])
        rows.append(["**Overall (all photos, both classes)**"] + [" / ".join(_f(f.get((k, a, "all", "mean"))) for a in APS) for k in KINDS])
        return [f"## {title}: every class and domain (AP50:95 / AP50 / AP75)", "", _table(["", "Mask", "Box"], rows), ""]

    if mean:
        md += full(f"Mean of the saved checkpoints ({len(periodic)} files)", mean)
    if "best" in flat:
        md += full(f"`best.pt` (epoch {epoch['best']})", flat["best"])
    out = run_dir / eval_dir / "summary.md"
    out.write_text("\n".join(md))
    cols = [f"{k}_{a}_{d}_{c}".lower() for k, a, d, c in keys]
    with open(run_dir / eval_dir / "summary_table.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["weights", "epoch", "in_checkpoint_mean", "primary_ci95_low", "primary_ci95_high"] + cols)
        for n in order:
            ci = files[n][1].get("primary", {}).get("ci95", [float("nan"), float("nan")])
            wr.writerow([n, epoch[n] if epoch[n] is not None else "", int(n in periodic), f"{ci[0]:.5f}", f"{ci[1]:.5f}"] + [f"{flat[n].get(k, float('nan')):.5f}" for k in keys])
        if mean:
            wr.writerow(["mean_of_saved_checkpoints", "", "", "", ""] + [f"{mean[k]:.5f}" for k in keys])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="run folder (repeat for several)")
    ap.add_argument("--first-epoch", type=int, default=FIRST_EPOCH)
    ap.add_argument("--eval-dir", default="eval", help="scoring folder inside the run (eval, or eval_iou0.7 for YOLO scored with NMS overlap 0.7)")
    a = ap.parse_args()
    for r in a.run:
        print(write_summary(r, a.first_epoch, a.eval_dir))


if __name__ == "__main__":
    main()
