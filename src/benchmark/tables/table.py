#!/usr/bin/env python
"""Benchmark table of protocol v3: one table of all models from what their runs wrote. CPU only; nothing is trained or
predicted.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/benchmark/tables/table.py                    -> results/benchmark/v3/benchmark_table.md and .csv
  $PY src/benchmark/tables/table.py --compare          also the paired comparisons -> results/benchmark/v3/compare/*.md and .json
  $PY src/benchmark/tables/table.py --compare --files best      compare the best.pt files only (fast)
  $PY src/benchmark/tables/table.py --compare --files averaged  compare the averaged-weights files only (fast)
(the table's own section of paired differences shows the kind of files of the LAST call: finish with a plain --compare)

Rows and run folders: src/benchmark/configs/benchmark_v3.yaml. A row whose run is missing or not scored yet is shown as such.

The table: for every model the mean of its saved checkpoints from epoch
20 on (the headline: no choice of an epoch on the validation photos), its best.pt and the file with the weights of the
saved checkpoints averaged; mask and box AP50:95; the primary metric (H&E crypt, mean of ileum and colon), the overall
numbers (all validation photos, mean of the two classes) and every class and domain. Each model as its run scored it.

--compare: paired differences on the validation photos, every row minus each reference row, with the same duplicate
removal for every model first (class-aware box NMS at `box_nms`; it changes models that already remove duplicates
hardly at all). An arm = the stored predictions of its saved checkpoints (their mean per bootstrap draw), or of
best.pt with --files best. Intervals: 2.5 to 97.5 % of 1,000 paired draws over photos, and over patient groups where
a domain has at least 5 groups.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ROOT = Path(__file__).resolve().parents[3]
PRIMARY = "mask_ap_he_crypt"
COLS = [("Primary: H&E crypt mask", (PRIMARY,)), ("H&E crypt box", ("box_ap_he_crypt",)), ("Overall mask", ("mask_ap_all_mean",)),
        ("Overall box", ("box_ap_all_mean",)), ("Crypt mask ileum / colon / IHC", ("mask_ap_he_ileum_crypt", "mask_ap_he_colon_crypt", "mask_ap_ihc_crypt")),
        ("Gland mask ileum / colon / IHC", ("mask_ap_he_ileum_gland", "mask_ap_he_colon_gland", "mask_ap_ihc_gland"))]
METRICS = ("primary", "crypt_he_ileum", "crypt_he_colon", "crypt_ihc", "gland_he_ileum", "gland_he_colon", "gland_ihc")
LABEL = {"primary": "Primary: H&E crypt (mean of ileum and colon)", "crypt_he_ileum": "Crypt, H&E ileum", "crypt_he_colon": "Crypt, H&E colon",
         "crypt_ihc": "Crypt, IHC", "gland_he_ileum": "Gland, H&E ileum", "gland_he_colon": "Gland, H&E colon", "gland_ihc": "Gland, IHC"}


def f3(v):
    return "–" if v is None or v != v else f"{v:.3f}"


def newest(pattern, eval_dir):
    """Newest run folder matching the pattern (-> (folder or None, scored?))."""
    runs = sorted(p for p in ROOT.glob(pattern) if p.is_dir())
    scored = [p for p in runs if (p / eval_dir / "summary_table.csv").is_file()]
    return (scored[-1], True) if scored else ((runs[-1], False) if runs else (None, False))


def read_summary(run, eval_dir):
    """summary_table.csv -> {weights name: {column: float}} plus '_files' = the names that enter the checkpoint mean."""
    out, files = {}, []
    with open(run / eval_dir / "summary_table.csv") as fh:
        for r in csv.DictReader(fh):
            out[r["weights"]] = {k: (float(v) if v not in ("", None) else float("nan")) for k, v in r.items() if k != "weights"}
            if r.get("in_checkpoint_mean") == "1":
                files.append(r["weights"])
    out["_files"] = files
    return out


def cells(v):
    return [" / ".join(f3(v.get(k)) for k in keys) if v else "–" for _, keys in COLS]


def box_nms(dets, thr):
    """Class-aware greedy box NMS per image on the stored boxes (as src/models/fm/compare.py)."""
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


def compare(cfg, rows, out_dir, which, nb, log):
    from genest import evaluation as ge
    from genest.config import load_config
    d = load_config(cfg["data_config"])
    gt_path = Path(d["paths"]["derived"]) / d["variants"]["raw"] / "coco" / "val.json"
    gt = ge.load_gt(gt_path)
    ids = set(gt.getImgIds())
    preds = {}
    for r in rows:
        if not r["scored"]:
            continue
        avg = next((k for k in r["summary"] if k.startswith("avg")), None)
        names = ["best"] if which == "best" else (([avg] if avg else []) if which == "averaged" else r["summary"]["_files"])
        files = [r["run"] / r["eval"] / n / "predictions_val.json" for n in names]
        files = [f for f in files if f.is_file()]
        if not files:
            log(f"  {r['name']}: no stored predictions for {which}: left out of the comparisons")
            continue
        dl = []
        for f in files:
            dets = json.loads(f.read_text())
            if not {x["image_id"] for x in dets} <= ids:
                raise SystemExit(f"{f}: image ids are not those of {gt_path}")
            dl.append(box_nms(dets, cfg["box_nms"]) if cfg.get("box_nms") else dets)
        preds[r["name"]] = (dl, [str(f) for f in files])
        log(f"  {r['name']}: {len(files)} prediction file(s)")
    ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]  # noqa: E731
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for ref in cfg["references"]:
        if ref not in preds:
            log(f"  reference {ref}: not available yet")
            continue
        arms = {ref: preds[ref][0], **{n: v[0] for n, v in preds.items() if n != ref}}
        if len(arms) < 2:
            continue
        log(f"  paired bootstrap against {ref}: {len(arms) - 1} arm(s), {nb} draws")
        res = ge.paired_bootstrap(gt, arms, nb=nb, seed=0)
        table, md = {}, []
        for name in arms:
            if name == ref:
                continue
            table[name] = {}
            for k in METRICS:
                if k not in res["point"][name]:
                    continue
                di = res["draws"]["image"][name][k] - res["draws"]["image"][ref][k]
                g = res["draws"]["group"][name].get(k)
                row = {"value": res["point"][name][k], "reference": res["point"][ref][k], "diff": res["point"][name][k] - res["point"][ref][k], "ci_image": ci(di),
                       "ci_group": ci(g - res["draws"]["group"][ref][k]) if g is not None and len(g) else None, "share_of_draws_above_0": float((di > 0).mean())}
                table[name][k] = row
                md.append(f"| {name} | {LABEL[k]} | {f3(row['value'])} | {f3(row['reference'])} | {row['diff']:+.3f} | [{row['ci_image'][0]:+.3f}, {row['ci_image'][1]:+.3f}] | "
                          + (f"[{row['ci_group'][0]:+.3f}, {row['ci_group'][1]:+.3f}]" if row["ci_group"] else "–") + " |")
            p = table[name]["primary"]
            lines.append(f"| {name} | {ref} | {f3(p['value'])} | {f3(p['reference'])} | {p['diff']:+.3f} | [{p['ci_image'][0]:+.3f}, {p['ci_image'][1]:+.3f}] |")
        stem = "against_" + "".join(c if c.isalnum() else "_" for c in ref).strip("_") + f"_{which}"
        (out_dir / f"{stem}.json").write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "reference": ref, "files_per_arm": which, "box_nms": cfg.get("box_nms"),
                                                         "nb": nb, "n_groups": res["n_groups"], "files": {n: preds[n][1] for n in arms}, "table": table}, indent=1))
        (out_dir / f"{stem}.md").write_text(
            f"# Paired comparison against {ref} ({time.strftime('%Y-%m-%d %H:%M:%S')})\n\n"
            f"{len(gt.getImgIds())} validation photos of protocol v3; {nb} paired bootstrap draws (the same resamples for every model). An arm = "
            + {"best": "its best.pt", "averaged": "the one file with the weights of its saved checkpoints averaged"}.get(which, "the mean of its saved checkpoints from epoch 20 on")
            + f". Before scoring, every model's predictions went through the "
            f"same class-aware box NMS at IoU {cfg.get('box_nms')}. Mask AP50:95; differences are model minus {ref}.\n\n"
            "| Model | Metric | Value | Reference | Difference | 95 % interval (photos) | 95 % interval (groups) |\n|---|---|---|---|---|---|---|\n" + "\n".join(md) + "\n")
        log(f"  written: {out_dir / (stem + '.md')}")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs" / "benchmark_v3.yaml"))
    ap.add_argument("--compare", action="store_true", help="also the paired comparisons (reads the stored predictions; minutes)")
    ap.add_argument("--files", choices=("checkpoints", "best", "averaged"), default="checkpoints", help="--compare: the files of an arm")
    ap.add_argument("--nb", type=int, default=1000)
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    out = Path(cfg["results"])
    if not str(out).rstrip("/").endswith("/results/benchmark/v3"):
        raise SystemExit(f"{a.config}: results = {out} is not results/benchmark/v3")
    out.mkdir(parents=True, exist_ok=True)
    log = lambda m: print(m, flush=True)  # noqa: E731
    rows = []
    for r in cfg["rows"]:
        ev = r.get("eval", "eval")
        run, scored = newest(r["run"], ev)
        row = {"name": r["name"], "images": r["images"], "run": run, "eval": ev, "scored": scored, "summary": read_summary(run, ev) if scored else None}
        if run is not None:
            sf = run / "STATUS"
            row["status"] = sf.read_text().split()[0] if sf.is_file() else "?"
        rows.append(row)
        log(f"{r['name']}: " + (f"{run.relative_to(ROOT)} ({ev})" if scored else ("run found, not scored yet: " + str(run.relative_to(ROOT)) if run else "no run yet")))
    kinds = [("Mean of the saved checkpoints from epoch 20 on (headline)", lambda s: s.get("mean_of_saved_checkpoints"), lambda s: f"{len(s['_files'])} files"),
             ("`best.pt`", lambda s: s.get("best"), lambda s: f"epoch {int(s['best']['epoch'])}" if s.get("best") and s["best"]["epoch"] == s["best"]["epoch"] else ""),
             ("One file with the weights of the saved checkpoints averaged", lambda s: next((s[k] for k in s if k.startswith("avg")), None),
              lambda s: next((k for k in s if k.startswith("avg")), ""))]
    md = [f"# Benchmark of protocol v3 ({time.strftime('%Y-%m-%d %H:%M:%S')})", "",
          "245 validation photos, scored in the 0.5 µm/px frame with `genest.evaluation`; mask and box AP50:95; seed 0 for every model. "
          "**Primary** = H&E crypt, the mean of ileum and colon. **Overall** = all validation photos, mean of the two classes. "
          "Every model as its own run scored it (`<run>/eval/summary.md`); the image set and input size differ between rows and are named. "
          "Written by `src/benchmark/tables/table.py` from `src/benchmark/configs/benchmark_v3.yaml`.", ""]
    flat = []
    for title, pick, note in kinds:
        md += [f"## {title}", "", "| Model | Images | " + " | ".join(c for c, _ in COLS) + " | From |", "|---|---|" + "---|" * (len(COLS) + 1)]
        for r in rows:
            if not r["scored"]:
                md.append(f"| {r['name']} | {r['images']} | " + " | ".join("–" for _ in COLS) + " | " + ("run not finished or not scored" if r["run"] else "not run yet") + " |")
                continue
            v = pick(r["summary"])
            md.append(f"| {r['name']} | {r['images']} | " + " | ".join(cells(v)) + f" | {note(r['summary']) if v else 'not made'} |")
            if v:
                flat.append({"table": title, "model": r["name"], "images": r["images"], "run": str(r["run"].relative_to(ROOT)), "eval": r["eval"],
                             **{k: v.get(k) for _, keys in COLS for k in keys}})
        md.append("")
    md += ["## Runs", "", "| Model | Run folder | Scoring folder | STATUS |", "|---|---|---|---|"]
    md += [f"| {r['name']} | " + (f"`{r['run'].relative_to(ROOT)}`" if r["run"] else "–") + f" | `{r['eval']}` | {r.get('status', '–')} |" for r in rows]
    if a.compare:
        log("paired comparisons")
        lines = compare(cfg, rows, out / "compare", a.files, a.nb, log)
        if lines:
            kind = {"best": "best.pt", "averaged": "averaged-weights file"}.get(a.files, "mean of the saved checkpoints")
            md += ["", f"## Paired differences on the primary metric ({kind}; same duplicate removal for every model, "
                   f"box NMS {cfg.get('box_nms')})", "", "| Model | Reference | Value | Reference value | Difference | 95 % interval (photos) |", "|---|---|---|---|---|---|"] + lines
            md += ["", "Every class and domain, and the intervals over patient groups: `results/benchmark/v3/compare/`."]
    (out / "benchmark_table.md").write_text("\n".join(md) + "\n")
    if flat:
        with open(out / "benchmark_table.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(flat[0]))
            w.writeheader()
            w.writerows(flat)
    log(f"written: {out / 'benchmark_table.md'}")


if __name__ == "__main__":
    main()
