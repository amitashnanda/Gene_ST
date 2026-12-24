#!/usr/bin/env python
"""One table of the scale probes of several encoders (probe_scales.py). CPU, reads metrics.json of the finished probe runs.

  cd Gene_ST;  <env spatial python> src/models/fm/probes/summarize_scales.py --out results/fm/v3/analysis/scale_probe_20261123 \\
        --run runs/fm/v3/probe/hibou_l/probe3_scales_hibou_l_t448_<stamp> --run ...uni/... --run ...uni2_h/...

Writes scales.csv (every set of scales x encoder) and summary.md (the sets that matter). B = grouped cross-validation on the 1,764 training photos
(the decision), blurred = the same on H&E photos reduced to 1.195 um/px and enlarged again, C = fitted on 1,764, scored on the 245
validation photos (the comparison with the earlier probes). Crypt IoU on H&E = mean of ileum and colon.
"""
import argparse
import csv
import json
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--run", action="append", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
M = {}
for r in a.run:
    m = json.loads((Path(r) / "metrics.json").read_text())
    M[m["encoder"]] = (Path(r), m)
ref = next(iter(M.values()))[1]["reference"]
cost = lambda n: sum((0.5 / float(s)) ** 2 for s in n.split("+")) / sum((0.5 / float(s)) ** 2 for s in ref.split("+"))   # encoder pixels relative to the pair used so far
NAME = {"hibou_l": "Hibou-L", "uni": "UNI", "uni2_h": "UNI2-h"}
sets = list(next(iter(M.values()))[1]["variants"])
rows = []
for enc, (_, m) in M.items():
    for n in sets:
        v = m["variants"][n]
        d, db = v["B"]["minus_ref"]["he_crypt"], v["B_blurred"]["minus_ref"]["he_crypt"]
        rows.append(dict(encoder=enc, scales=n, n_scales=len(n.split("+")), cost_relative_to_0_5_and_1=round(cost(n), 2), B_he_crypt=v["B"]["he"]["crypt"], B_minus_ref=d[0], B_lo=d[1], B_hi=d[2], B_group_lo=d[3], B_group_hi=d[4],
                         B_ileum_crypt=v["B"]["he_ileum"]["crypt"], B_colon_crypt=v["B"]["he_colon"]["crypt"], B_he_miou=v["B"]["he"]["mIoU"], B_ihc_miou=v["B"]["ihc"]["mIoU"],
                         B_blurred_he_crypt=v["B_blurred"]["he"]["crypt"], B_blurred_minus_ref=db[0], B_blurred_lo=db[1], B_blurred_hi=db[2], A_he_crypt=v["A"]["he"]["crypt"], C_he_crypt=v["C"]["he"]["crypt"], passes_rule=n in m["passing"]))
with open(out / "scales.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows([{k: (f"{x:.4f}" if isinstance(x, float) else x) for k, x in r.items()} for r in rows])
R = {(r["encoder"], r["scales"]): r for r in rows}
mean = lambda n: sum(R[(e, n)]["B_minus_ref"] for e in M) / len(M)
L = ["# Scale probes of three encoders", "", "Frozen last-block tokens, one linear layer, 448 px tiles, raw RGB, whole photo; 6 scales and 42 sets (6 singles, 15 pairs, 20 triples, all six). "
     "Numbers: crypt IoU on H&E (mean of ileum and colon) by grouped cross-validation on the 1,764 training photos (B), and its difference to the pair used so far "
     f"({ref} µm/px). Rule, fixed beforehand: replace the pair only if the difference is at least +0.01 with a 95 % interval above zero and not worse on blurred photos.", "",
     "Checks: the H&E mIoU on the 245 validation photos (C) is within 0.003 of the earlier probes of the same encoders.", "", "| Scales (µm/px) | Encoder cost | " + " | ".join(f"{NAME[e]}: IoU (difference [95 % over photos])" for e in M) + " | Mean difference | Passes the rule |", "|---|---|" + "---|" * len(M) + "---|---|"]
best = sorted(sets, key=lambda n: -mean(n))
show = [ref] + [n for n in ["0.25", "0.5", "0.75", "1", "1.5", "2"]] + [n for n in best if n not in ("0.25", "0.5", "0.75", "1", "1.5", "2", ref)][:12]
for n in show:
    c = " | ".join(f"{R[(e, n)]['B_he_crypt']:.3f} ({R[(e, n)]['B_minus_ref']:+.3f} [{R[(e, n)]['B_lo']:+.3f}, {R[(e, n)]['B_hi']:+.3f}])" for e in M)
    p = ", ".join(NAME[e] for e in M if R[(e, n)]["passes_rule"]) or "no"
    L.append(f"| {'**' + n + '** (used so far)' if n == ref else n} | {cost(n):.2f} | {c} | {mean(n):+.3f} | {p} |")
L += ["", "Blurred photos (as the enlarged large-intestine Visium patches): " + "; ".join(f"{NAME[e]}: {ref} {R[(e, ref)]['B_blurred_he_crypt']:.3f}, 0.5+1+1.5 {R[(e, '0.5+1+1.5')]['B_blurred_he_crypt']:.3f} "
      f"({R[(e, '0.5+1+1.5')]['B_blurred_minus_ref']:+.3f})" for e in M) + ".", "", "Runs: " + "; ".join(f"`{p}`" for p, _ in M.values()) + ". Every set: `scales.csv`.",
      "", "A probe is not a full run: a lead in a probe need not carry over to AP."]
(out / "summary.md").write_text("\n".join(L) + "\n")
print(out / "summary.md")
