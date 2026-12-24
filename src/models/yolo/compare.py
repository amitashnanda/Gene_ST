#!/usr/bin/env python
"""Paired comparison of YOLO runs: differences in the primary metric and per-domain AP
between arms, with paired bootstrap CIs on identical resamples of the validation images, averaged over seeds.

  cd Gene_ST; PYTHONPATH=src:src/models python -m yolo.compare --ref P1=runs/yolo/v3/P1_s0_a,runs/yolo/v3/P1_s1_b \\
      --arm P2=runs/yolo/v3/P2_s0_c --arm P3=runs/yolo/v3/P3_s0_d [--weights best] [--nb 1000] [--name phase1_P1family]

Each run must have been evaluated (eval/<weights>/predictions_val.json, yolo/evaluate.py). All runs are scored on the
same ground truth: the 0.5 µm/px validation set of the configured derived root (P0-family runs are mapped to it by the
evaluator). Image-level CIs for every domain; group-level CIs (patients / slides / donors resampled) where a domain
has >= 5 groups; the primary metric's group-level CI uses image draws for H&E ileum (one donor) and group draws for
H&E colon. Writes results/yolo/v3/compare/<name>.md and .json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2]
for p in (SRC, SRC / "models"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from genest.config import derived, load_config  # noqa: E402
from genest.evaluation import DOMAINS, load_gt, paired_bootstrap  # noqa: E402
from genest.runs import now  # noqa: E402

METRICS = ["primary"] + [f"{c}_{d}" for c in ("crypt", "gland") for d in DOMAINS]


def parse_arm(s):
    name, _, paths = s.partition("=")
    if not paths:
        raise SystemExit(f"--ref/--arm must be NAME=run[,run...]: {s!r}")
    return name, [Path(p).resolve() for p in paths.split(",") if p]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="reference arm NAME=run[,run...] (one run per seed)")
    ap.add_argument("--arm", action="append", required=True, help="compared arm NAME=run[,run...] (repeatable)")
    ap.add_argument("--weights", default="best", help="checkpoint scored in each run (best, last, epochN)")
    ap.add_argument("--nb", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    cfg = load_config()
    arms = dict([parse_arm(args.ref)] + [parse_arm(a) for a in args.arm])
    ref = parse_arm(args.ref)[0]
    gt_path = derived(cfg, cfg["variants"]["raw"]) / "coco" / "val.json"
    gt = load_gt(gt_path)
    runs, img_sets = {}, set()
    for a, paths in arms.items():
        runs[a] = []
        for r in paths:
            ev = r / "eval" / args.weights
            m = json.loads((ev / "metrics.json").read_text())
            if Path(m["ground_truth"]).resolve() != gt_path.resolve() and not m["ground_truth"].endswith("coco/val.json"):
                raise SystemExit(f"{r}: evaluated on {m['ground_truth']}, not {gt_path}")
            dets = json.loads((ev / "predictions_val.json").read_text())
            img_sets.add(m["n_images"])
            runs[a].append(dets)
    if len(img_sets) != 1:
        raise SystemExit(f"runs were evaluated on different numbers of validation images: {img_sets}")
    res = paired_bootstrap(gt, runs, nb=args.nb, seed=args.seed)

    def ci(x):
        return [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]

    table = {}
    for a in runs:
        rows = {}
        for k in METRICS:
            if k not in res["point"][a]:
                continue
            row = {"value": res["point"][a][k]}
            if a != ref and k in res["point"][ref]:
                row["diff"] = res["point"][a][k] - res["point"][ref][k]
                di = res["draws"]["image"][a][k] - res["draws"]["image"][ref][k]
                row["diff_ci95_image"] = ci(di)
                if res["draws"]["group"][a].get(k) is not None and len(res["draws"]["group"][a].get(k, [])):
                    row["diff_ci95_group"] = ci(res["draws"]["group"][a][k] - res["draws"]["group"][ref][k])
            rows[k] = row
        table[a] = rows
    name = args.name or f"compare_{'_'.join(runs)}_{args.weights}"
    out = Path(cfg["paths"]["yolo_results"]) / "compare"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"created": now(), "weights": args.weights, "reference": ref,
                                                  "runs": {a: [str(p) for p in ps] for a, ps in arms.items()},
                                                  "n_seeds": res["n_seeds"], "n_groups": res["n_groups"],
                                                  "nb": args.nb, "table": table}, indent=1))
    md = [f"# Paired comparison vs {ref} ({args.weights}.pt)", "",
          f"Created {now()}; {args.nb} paired bootstrap draws; seeds per arm: {res['n_seeds']}; validation groups per "
          f"domain: {res['n_groups']}. Differences are arm − {ref}; CIs are 2.5–97.5 % of paired draws (image level; "
          "group level where a domain has ≥ 5 groups).", "",
          "| arm | metric | value | diff vs ref | 95 % CI (images) | 95 % CI (groups) |", "|---|---|---|---|---|---|"]
    for a, rows in table.items():
        for k, r in rows.items():
            d = r.get("diff")
            md.append(f"| {a} | {k} | {r['value']:.3f} | {'' if d is None else f'{d:+.3f}'} | "
                      + (f"[{r['diff_ci95_image'][0]:+.3f}, {r['diff_ci95_image'][1]:+.3f}]" if "diff_ci95_image" in r else "")
                      + " | " + (f"[{r['diff_ci95_group'][0]:+.3f}, {r['diff_ci95_group'][1]:+.3f}]" if "diff_ci95_group" in r else "")
                      + " |")
    (out / f"{name}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwritten: {out / (name + '.md')}")


if __name__ == "__main__":
    main()
