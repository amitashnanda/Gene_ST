#!/usr/bin/env python
"""Step 4: tables over all results; on an annotated slide also how far each model's spots (barcodes) agree with those of the annotated crypts. CPU, env spatial.
As small_intestine_A1/code/summarize.py with the sample's values. Changes: a slide without annotation gets the descriptive columns only; A1's tables about its cluster 5
(villus tips on A1; cluster numbers mean other things on another slide) are replaced by one table for every cluster (cluster_presence.csv).

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/spatial/bin/python code_multi/summarize.py
-> summary/crypts_all.csv (every predicted and annotated crypt), per_result.csv (model x weights x patch set), per_model.csv (model x weights), clusters.csv (clusters of the
   crypt spots), cluster_presence.csv (share of crypts with a spot of each cluster), SUMMARY.md
A barcode counts once per patch set. Agreement (annotated slides): barcodes in any predicted crypt against barcodes in any annotated crypt of the same patch set (share found,
share right, Jaccard); "same crypt" = over the predicted crypts that match an annotated one (overlap >= 0.5), the Jaccard of the two crypts' barcode sets."""
import csv
import json
import time
from collections import Counter

import numpy as np

from common import ANNOTATED, ANNOTATION, CFG, HERE, RESULTS, ROOT, SETS, SUMMARY, TITLE

f3 = lambda v: "–" if v != v or v == "" else f"{v:.3f}"                                                                  # noqa: E731
pc = lambda v: "–" if v != v or v == "" else f"{100 * v:.0f} %"                                                          # noqa: E731
ORDER = {"averaged": 0, "best": 1, "last": 2, "reference": 0}


def load():
    R = {}
    for d in sorted(RESULTS.glob("*/*/*/*")):
        if not (d / "DONE").is_file():
            continue
        J = json.loads((d / "crypts_slide.json").read_text())
        rows = list(csv.DictReader(open(d / "crypts.csv")))
        ann = {(p["patch_name"], x["detection_id"]): (x.get("annotation") or {}).get("annotated_crypt") for p in J["patches"] for x in p["detections"]}
        for r in rows:
            r["_b"] = set(r["barcodes"].split(";")) - {""}
            r["_a"] = ann[(r["patch_name"], int(r["crypt_id"]))]
        R[(J["category"], J["model"], J["weights"], J["patch_set"])] = dict(title=J["title"], rows=rows, thr=J["threshold_crypt"])
    return R


def has(r, cl):
    return any(x.startswith(f"{cl}:") for x in r["clusters"].split(";"))


def main():
    SUMMARY.mkdir(exist_ok=True)
    R = load()
    AC, AM, _ = ANNOTATION
    cols = [c for c in next(v for v in R.values() if v["rows"])["rows"][0] if not c.startswith("_")]
    with open(SUMMARY / "crypts_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for v in R.values():
            w.writerows(v["rows"])
    if ANNOTATED:
        gt = {s: R[(AC, AM, "reference", s)]["rows"] for s in SETS}
        gtb = {s: set().union(*[r["_b"] for r in gt[s]]) for s in SETS}
        gtc = {s: {(r["patch_name"], int(r["crypt_id"])): r["_b"] for r in gt[s]} for s in SETS}
        S = {(r["category"], r["model"], r["weights"], r["patch_set"]): r for r in csv.DictReader(open(ROOT / "results/benchmark/v3/visium_20261125/scores/scores.csv")) if r["cls"] == "Crypt"}
    out, differ, checked = [], [], 0
    for (c, m, w, s), v in R.items():
        rows = v["rows"]
        b = set().union(*[r["_b"] for r in rows]) if rows else set()
        u = [r for r in rows if not r["duplicate_of"]]
        row = dict(category=c, model=m, title=v["title"], weights=w, patch_set=s, threshold=v["thr"] if v["thr"] is not None else "", crypts=len(rows), crypts_with_spots=sum(int(r["spots"]) > 0 for r in rows),
                   different_crypts=len(u), touching_frame=sum(r["touches_patch_border"] == "1" for r in rows), barcodes=len(b),
                   spots_per_crypt=round(float(np.mean([int(r["spots"]) for r in rows])), 2) if rows else "", spots_on_tissue_per_crypt=round(float(np.mean([int(r["spots_on_tissue"]) for r in rows])), 2) if rows else "",
                   median_area_um2=round(float(np.median([float(r["area_um2"]) for r in rows])), 0) if rows else "", median_length_um=round(float(np.median([float(r["length_um"]) for r in rows])), 0) if rows else "",
                   longer_than_500_um=sum(float(r["length_um"]) > 500 for r in rows))
        if ANNOTATED:
            right = [r for r in rows if r["annotation_right"] == "1"]
            jac = [len(r["_b"] & gtc[s][(r["patch_name"], r["_a"])]) / max(1, len(r["_b"] | gtc[s][(r["patch_name"], r["_a"])])) for r in right] if c != AC else []
            both = len(b & gtb[s])
            short = [r for r in rows if float(r["length_um"]) <= 500]
            bs = set().union(*[r["_b"] for r in short]) if short else set()
            row.update(right=len(right), false=len(rows) - len(right), annotated=len(gt[s]), missed=len(gt[s]) - len(right), annotated_barcodes=len(gtb[s]), barcodes_in_both=both,
                       share_of_annotated_found=round(both / len(gtb[s]), 4) if gtb[s] else "", share_of_found_annotated=round(both / len(b), 4) if b else "",
                       jaccard=round(both / len(b | gtb[s]), 4) if b | gtb[s] else "", same_crypt_jaccard=round(float(np.mean(jac)), 4) if jac else "",
                       right_500=sum(r["annotation_right"] == "1" for r in short), false_500=sum(r["annotation_right"] != "1" for r in short), barcodes_500=len(bs),
                       found_500=round(len(bs & gtb[s]) / len(gtb[s]), 4) if gtb[s] else "", right_share_500=round(len(bs & gtb[s]) / len(bs), 4) if bs else "",
                       jaccard_500=round(len(bs & gtb[s]) / len(bs | gtb[s]), 4) if bs | gtb[s] else "")
            t = S.get((c, m, w, SETS[s]["key"]))
            if t is not None and c != AC:
                checked += 1
                if (int(t["TP"]), int(t["FP"])) != (len(right), len(rows) - len(right)):
                    differ.append((c, m, w, s, len(right), int(t["TP"])))
        out.append(row)
    key = "jaccard" if ANNOTATED else "barcodes"
    rank = {}
    for r in out:
        if r["weights"] == "averaged" and r[key] != "":
            rank[(r["category"], r["model"])] = rank.get((r["category"], r["model"]), 0) + r[key]
    out.sort(key=lambda r: (r["category"] != AC, -rank.get((r["category"], r["model"]), 9), ORDER[r["weights"]], list(SETS).index(r["patch_set"])))
    with open(SUMMARY / "per_result.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    pm = []
    for (c, m, w) in dict.fromkeys((r["category"], r["model"], r["weights"]) for r in out):
        q = [r for r in out if (r["category"], r["model"], r["weights"]) == (c, m, w)]
        sm = lambda k: sum(r[k] for r in q)                                                                               # noqa: E731
        mn = lambda k: float(np.mean([r[k] for r in q if r[k] != ""])) if any(r[k] != "" for r in q) else float("nan")      # noqa: E731
        d = dict(category=c, model=m, title=q[0]["title"], weights=w, crypts=sm("crypts"), crypts_with_spots=sm("crypts_with_spots"), different_crypts=sm("different_crypts"),
                 barcodes_per_set="/".join(str(r["barcodes"]) for r in q), spots_per_crypt=round(mn("spots_per_crypt"), 2), median_length_um=round(mn("median_length_um"), 0),
                 longer_than_500_um=sm("longer_than_500_um"))
        if ANNOTATED:
            d.update(right=sm("right"), false=sm("false"), missed=sm("missed"), share_of_annotated_found=round(mn("share_of_annotated_found"), 4), share_of_found_annotated=round(mn("share_of_found_annotated"), 4),
                     jaccard=round(mn("jaccard"), 4), same_crypt_jaccard=round(mn("same_crypt_jaccard"), 4) if mn("same_crypt_jaccard") == mn("same_crypt_jaccard") else "",
                     right_500=sm("right_500"), false_500=sm("false_500"), found_500=round(mn("found_500"), 4), right_share_500=round(mn("right_share_500"), 4), jaccard_500=round(mn("jaccard_500"), 4))
        pm.append(d)
    with open(SUMMARY / "per_model.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pm[0]))
        w.writeheader()
        w.writerows(pm)
    # clusters of the crypt spots (each barcode once per patch set)
    cl = {r["barcode"]: r["cluster"] for r in csv.DictReader(open(HERE / "spots" / "spots.csv"))}
    names = sorted({v for v in cl.values() if v}, key=lambda x: int(x.split("_")[1]))
    with open(SUMMARY / "clusters.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["category", "model", "title", "weights", "patch_set", "barcodes"] + names)
        for (c, m, wg, s), v in R.items():
            b = set().union(*[r["_b"] for r in v["rows"]]) if v["rows"] else set()
            n = Counter(cl[x] for x in b)
            w.writerow([c, m, v["title"], wg, s, len(b)] + [n.get(k, 0) for k in names])
    # every cluster: which share of the crypts holds a spot of it (averaged weights, all models together; the final model; the annotated crypts)
    P = [r for v in R.values() for r in v["rows"]]
    M = [r for r in P if r["category"] != AC and r["weights"] == "averaged" and int(r["spots"]) > 0]
    fc, fm, fw = CFG["final_model"]
    FM = [r for r in P if (r["category"], r["model"], r["weights"]) == (fc, fm, fw) and int(r["spots"]) > 0]
    groups = [("final model", FM), ("all models", M)]
    if ANNOTATED:
        G_ = [r for r in P if r["category"] == AC and int(r["spots"]) > 0]
        groups = [("annotated", G_), ("right, all models", [r for r in M if r["annotation_right"] == "1"]), ("false, all models", [r for r in M if r["annotation_right"] != "1"])] + groups
    with open(SUMMARY / "cluster_presence.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cluster"] + [f"{g}: crypts with it" for g, _ in groups] + [f"{g}: share" for g, _ in groups])
        for k in names:
            w.writerow([k] + [sum(has(r, k) for r in q) for _, q in groups] + [round(sum(has(r, k) for r in q) / len(q), 4) if q else "" for _, q in groups])
    # ---- SUMMARY.md
    n_spot = list(csv.DictReader(open(HERE / "spots" / "spots.csv")))
    models = {(c, m) for c, m, *_ in R if c != AC}
    sets = ", ".join(f"`{s}` ({sum(1 for _ in SETS[s]['dir'].glob('*.png'))} patches)" for s in SETS)
    L = [f"# Crypts of the Visium slide {TITLE}: barcodes of every model ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"{len(models)} models ({len({m for c, m in models if c != 'ensemble'})} trained models, {len({m for c, m in models if c == 'ensemble'})} ensembles), each with averaged, best and last weights, on {sets}"
         + (", and the annotated crypts in the same form" if ANNOTATED else "") + f": {len(R)} folders, {sum(len(v['rows']) for v in R.values()):,} crypts, "
         f"{sum(int(r['spots']) > 0 for v in R.values() for r in v['rows']):,} with at least one spot. Crypts (U-shaped) only. The method is the one of `small_intestine_A1` (the old "
         "`preprocess.py`); what differs is listed in `../code_multi/README.md`.", "",
         f"- **Spots:** {len(n_spot):,} spots on tissue, {sum(r['passes_filter'] == '1' for r in n_spot):,} pass the filter (at least 2,000 counts); only these can belong to a crypt. A spot belongs "
         "to a crypt when its circle (65 µm) touches the crypt's outline.",
         "- **Crypts** = predicted crypts at or above each model's own threshold, every patch by itself (a crypt in two overlapping patches counts twice); **different crypts** = copies from "
         "overlapping patches counted once.",
         "- **Clusters:** Leiden clusters of this slide (step 1); their numbers are this slide's own and do not match A1's. What they are: `cluster_markers.md` (step 7)."]
    if ANNOTATED:
        A_ = [r for r in pm if r["category"] == AC][0]
        L += ["- **Barcodes found / right:** share of the barcodes of the annotated crypts that also lie in a predicted crypt, and share of the predicted crypts' barcodes that also lie in an "
              "annotated crypt. **Jaccard** = both together. **Same crypt** = for predicted crypts that match an annotated one, how far the two barcode sets agree. The annotation was made by the "
              "user, is not verified by a pathologist and may miss crypts.",
              f"- The annotation itself: {A_['crypts']} annotated U-shaped crypts, {A_['barcodes_per_set']} barcodes, {A_['spots_per_crypt']} spots per crypt.", "",
              "## Averaged weights, sorted by the agreement of the barcodes", "",
              "| Model | Crypts (different) | Right / false / missed | Barcodes | Barcodes found | Barcodes right | Jaccard | Same crypt | Spots per crypt | Longer than 500 µm |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        avg = sorted([r for r in pm if r["weights"] == "averaged"], key=lambda r: -(r["jaccard"] if r["jaccard"] == r["jaccard"] else -1))
        L += [f"| {r['title']} | {r['crypts']} ({r['different_crypts']}) | {r['right']} / {r['false']} / {r['missed']} | {r['barcodes_per_set']} | {pc(r['share_of_annotated_found'])} | "
              f"{pc(r['share_of_found_annotated'])} | {f3(r['jaccard'])} | {f3(r['same_crypt_jaccard'])} | {r['spots_per_crypt']} | {r['longer_than_500_um']} |" for r in avg]
        L += ["", "## Averaged weights, predicted crypts longer than 500 µm left out", "",
              "The limit comes from the training photos of the small intestine; shown here for comparison. Nothing was removed from the files.", "",
              "| Model | Right / false crypts, all | Right / false, at most 500 µm | Barcodes found | Barcodes right | Jaccard (all crypts) |", "|---|---|---|---|---|---|"]
        L += [f"| {r['title']} | {r['right']} / {r['false']} | {r['right_500']} / {r['false_500']} | {pc(r['found_500'])} | {pc(r['right_share_500'])} | **{f3(r['jaccard_500'])}** ({f3(r['jaccard'])}) |"
              for r in sorted(avg, key=lambda r: -(r["jaccard_500"] if r["jaccard_500"] == r["jaccard_500"] else -1))]
        L += ["", "## Best and last weights (Jaccard of the barcodes; right / false / missed crypts)", "", "| Model | Averaged | `best.pt` | `last.pt` |", "|---|---|---|---|"]
        g = {(r["category"], r["model"], r["weights"]): r for r in pm}
        for r in avg:
            if r["category"] == AC:
                continue
            z = lambda w: (lambda q: f"{f3(q['jaccard'])} ({q['right']} / {q['false']} / {q['missed']})")(g[(r["category"], r["model"], w)]) if (r["category"], r["model"], w) in g else "–"  # noqa: E731
            L.append(f"| {r['title']} | {z('averaged')} | {z('best')} | {z('last')} |")
    else:
        note = ("- **No annotation on these patches:** right and false crypts cannot be told apart here; the tables describe what each model found. The annotated patch set "
                "of this section (`final_patches_new`; `../SUMMARY.md`) shows how many predicted crypts were right there.") if CFG["tissue"] == "li" else (
               "- **No annotation on this slide:** right and false crypts cannot be told apart here; the tables describe what each model found. "
               "Look at long crypts and at crypts with spots of the villus clusters with care (`length_um`, clusters).")   # li: old colon patches
        L += [note, "",
              "## Averaged weights, sorted by the number of barcodes", "",
              "| Model | Crypts (different) | With spots | Barcodes | Spots per crypt | Median length (µm) | Longer than 500 µm |", "|---|---|---|---|---|---|---|"]
        avg = sorted([r for r in pm if r["weights"] == "averaged"], key=lambda r: -int(r["barcodes_per_set"].split("/")[0]))
        L += [f"| {r['title']} | {r['crypts']} ({r['different_crypts']}) | {r['crypts_with_spots']} | {r['barcodes_per_set']} | {r['spots_per_crypt']} | {r['median_length_um']:.0f} | {r['longer_than_500_um']} |" for r in avg]
        L += ["", "## Best and last weights (crypts / barcodes)", "", "| Model | Averaged | `best.pt` | `last.pt` |", "|---|---|---|---|"]
        g = {(r["category"], r["model"], r["weights"]): r for r in pm}
        for r in avg:
            z = lambda w: (lambda q: f"{q['crypts']} / {q['barcodes_per_set']}")(g[(r["category"], r["model"], w)]) if (r["category"], r["model"], w) in g else "–"                      # noqa: E731
            L.append(f"| {r['title']} | {z('averaged')} | {z('best')} | {z('last')} |")
    L += ["", "## Clusters in the crypts", "", "Share of crypts (with at least one spot) that hold a spot of each cluster; averaged weights. The clusters come from the expression alone; "
          "what each one is: `cluster_markers.md`.", "", "| Cluster | " + " | ".join(g for g, _ in groups) + " |", "|---|" + "---|" * len(groups)]
    for k in names:
        L.append(f"| {k} | " + " | ".join(f"{sum(has(r, k) for r in q):,} of {len(q):,} ({100 * sum(has(r, k) for r in q) / max(1, len(q)):.0f} %)" for _, q in groups) + " |")
    L += ["", "## Files", "", "- `per_result.csv`: one row per model, weights and patch set. `per_model.csv`: per model and weights. `crypts_all.csv`: every crypt with its barcodes, size, length, "
          "flags. `clusters.csv`: clusters of the crypt spots. `cluster_presence.csv`: the table above.",
          "- Per result: `../results/<category>/<model>/<weights>/<patch set>/extracted_regions/crypts/` (five files per crypt), `crypts.csv`, `crypts_slide.json`, `barcode_visualizations/`, `patches_with_all_spots/`."]
    if ANNOTATED:
        L.append(f"- Check: right and false crypts here (outlines on the slide) against the scores on the annotation (masks in the patch, `results/benchmark/v3/visium_20261125/scores/scores.csv`): "
                 f"{checked - len(differ)} of {checked} results have the same numbers" + (f"; the others differ by at most {max(abs(x[4] - x[5]) for x in differ)} crypt(s) at the overlap limit of 0.5." if differ else "."))
    (SUMMARY / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(len(out), "rows;", f"checked against the scores: {checked}, differ: {len(differ)} {differ[:5]}" if ANNOTATED else "no annotation")
    print("\n".join(L[:16]))


if __name__ == "__main__":
    main()
