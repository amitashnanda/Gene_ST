#!/usr/bin/env python
"""The README.md of one sample folder, from its own outputs (numbers are read, not typed): what the folder holds, its numbers, the checks of step 5 (from the last run log),
the test of step 6, the clusters of step 7. Env spatial; run after all steps.

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/spatial/bin/python code_multi/write_readme.py"""
import csv
import re
import subprocess

from common import ANNOTATED, CFG, HERE, RESULTS, SAMPLE, SETS, SPOTS, SUMMARY, TITLE

STUDY = {"si": "small intestine, PMID 34845373", "li": "adult colon, GSE158328"}


def main():
    spots = list(csv.DictReader(open(SPOTS / "spots.csv")))
    n_pass = sum(r["passes_filter"] == "1" for r in spots)
    clusters = sorted({r["cluster"] for r in spots if r["cluster"]}, key=lambda c: int(c.split("_")[1]))
    pm = list(csv.DictReader(open(SUMMARY / "per_model.csv")))
    pr = list(csv.DictReader(open(SUMMARY / "per_result.csv")))
    models = {(r["category"], r["model"]) for r in pm if r["category"] != "annotation"}
    n_ens = len({m for c, m in models if c == "ensemble"})
    crypts = sum(int(r["crypts"]) for r in pr if r["category"] != "annotation")
    with_spots = sum(int(r["crypts_with_spots"]) for r in pr if r["category"] != "annotation")
    log = sorted((HERE / "logs").glob("run_*.log"))[-1].read_text()
    checks = [ln.strip() for ln in log.splitlines() if re.search(r"random crypts|patches against|spot positions in spots.csv|crypts: same spots", ln)]
    genes = re.search(r"^\((\d+), (\d+)\)", log, re.M)
    disk = subprocess.run(["du", "-sh", str(RESULTS)], capture_output=True, text=True).stdout.split()[0]
    cm = list(csv.DictReader(open(SUMMARY / "cluster_markers.csv")))
    pos = (SUMMARY / "crypt_position_test.md").read_text().splitlines()
    sets = ", ".join(f"`{s}` ({sum(1 for _ in SETS[s]['dir'].glob('*.png'))} patches)" for s in SETS)
    L = [f"# {TITLE[0].upper() + TITLE[1:]}: barcodes of the predicted crypts", "",
         f"Visium sample {SAMPLE} ({STUDY[CFG['tissue']]}). For every model ({len(models) - n_ens} trained models" + (f", {n_ens} ensembles" if n_ens else "") +
         f") with averaged, best and last weights, on the patch set {sets}: which Visium spots lie in each predicted **crypt** (U-shaped), with their expression"
         + ("; the annotated crypts are treated the same way (reference)." if ANNOTATED else ". This slide is not annotated."),
         "Same method, files and layout as `../small_intestine_A1` ; code: `../code_multi`. Every file is explained in `../README.md`. "
         "Start with `summary/SUMMARY.md`.", "",
         "| | |", "|---|---|",
         f"| Spots on tissue / passing the filter (at least 2,000 counts) | {len(spots):,} / {n_pass:,} |",
         f"| Genes (in at least 10 spots) | {int(genes.group(2)):,} |" if genes else "| Genes | – |",
         f"| Leiden clusters (resolution 0.7) | {len(clusters)}; what they are: `summary/cluster_markers.md` |",
         f"| Results (model x weights) | {len(pr) - (1 if ANNOTATED else 0)}" + (" and the annotation" if ANNOTATED else "") + " |",
         f"| Predicted crypts / with at least one spot (all results) | {crypts:,} / {with_spots:,} |",
         f"| Disk (`results/`) | {disk} |",
         f"| Visium data | `data/`: counts and `spatial/` copied from `dataset/visium/`, md5 checked; slide `{CFG['slide'].relative_to(CFG['slide'].parents[3])}` read in place |", "",
         "## Checks (step 5, last run)", ""] + [f"- {c}" for c in checks] + ["",
         "## Where in the crypt do the spots lie (step 6, `summary/crypt_position_test.md`)", ""] + [ln for ln in pos[2:6] if ln.strip()] + ["",
         "## Clusters (step 7, suggestions from marker genes, to be checked)", "", "| Cluster | Spots | Suggested zone | Top genes |", "|---|---|---|---|"]
    L += [f"| {r['cluster']} | {r['spots']} | {r['suggested_zone']} | {', '.join(r['top_genes'].split(', ')[:6])} |" for r in cm]
    L += ["", "## Before using it"]
    if ANNOTATED:
        L += ["- Right and false crypts by the manual annotation are in `summary/SUMMARY.md` (per model) and `summary/crypts_all.csv` (`annotation_right`). The annotation is not verified by a "
              "pathologist and may miss crypts."]
    else:
        L += ["- **No annotation on this slide:** right and false crypts cannot be told apart. "
              "`summary/cluster_presence.csv` shows how many crypts hold a spot of each cluster: a crypt with a spot of a villus-tip cluster (genes APOA4, APOA1, APOC3) reaches up between villi."]
    L += ["- A crypt found in two overlapping patches counts twice: keep the rows with an empty `duplicate_of`.",
          "- Spots below 2,000 counts are left out; the circle of 65 µm is Space Ranger's value (printed spots are 55 µm wide).",
          "- Cluster numbers are this slide's own; they do not match A1's or another slide's."]
    (HERE / "README.md").write_text("\n".join(L) + "\n")
    print((HERE / "README.md").read_text()[:1500])


if __name__ == "__main__":
    main()
