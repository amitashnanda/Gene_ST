#!/usr/bin/env python
"""Step 4: tables over all results, and how far each model's spots (barcodes) agree with those of the annotated crypts. CPU, env spatial, one minute.

   PYTHONNOUSERSITE=1 /path/to/envs/spatial/bin/python code/summarize.py
-> summary/crypts_all.csv (every predicted and annotated crypt), per_result.csv (model x weights x patch set), per_model.csv (model x weights, over the three sets),
   clusters.csv (which clusters the crypt spots belong to), SUMMARY.md
A barcode counts once per patch set. Agreement: barcodes in any predicted crypt against barcodes in any annotated crypt of the same patch set (share found, share right, Jaccard);
"same crypt" = over the predicted crypts that match an annotated one (overlap >= 0.5), the Jaccard of the two crypts' barcode sets."""
import csv
import json
import time
from collections import Counter

import numpy as np

from common import ANNOTATION, HERE, RESULTS, SETS, SUMMARY

ROOT = HERE.parents[1]
f3 = lambda v: "–" if v != v else f"{v:.3f}"                                                                             # noqa: E731
pc = lambda v: "–" if v != v else f"{100 * v:.0f} %"                                                                     # noqa: E731


def load():
    R = {}
    for d in sorted(RESULTS.glob("*/*/*/*")):
        if not (d / "DONE").is_file():
            continue
        J = json.loads((d / "crypts_slide.json").read_text())
        rows = list(csv.DictReader(open(d / "crypts.csv")))
        ann = {(p["patch_name"], x["detection_id"]): x["annotation"]["annotated_crypt"] for p in J["patches"] for x in p["detections"]}
        for r in rows:
            r["_b"] = set(r["barcodes"].split(";")) - {""}
            r["_a"] = ann[(r["patch_name"], int(r["crypt_id"]))]
        R[(J["category"], J["model"], J["weights"], J["patch_set"])] = dict(title=J["title"], rows=rows, thr=J["threshold_crypt"])
    return R


def main():
    SUMMARY.mkdir(exist_ok=True)
    R = load()
    AC, AM, _ = ANNOTATION
    cols = [c for c in next(iter(R.values()))["rows"][0] if not c.startswith("_")]
    with open(SUMMARY / "crypts_all.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for v in R.values():
            w.writerows(v["rows"])
    gt = {s: R[(AC, AM, "reference", s)]["rows"] for s in SETS}
    gtb = {s: set().union(*[r["_b"] for r in gt[s]]) for s in SETS}
    gtc = {s: {(r["patch_name"], int(r["crypt_id"])): r["_b"] for r in gt[s]} for s in SETS}
    S = {(r["category"], r["model"], r["weights"], r["patch_set"]): r for r in csv.DictReader(open(ROOT / "results/benchmark/v3/visium_20261125/scores/scores.csv")) if r["cls"] == "Crypt"}
    out, differ = [], []
    for (c, m, w, s), v in R.items():
        rows = v["rows"]
        b = set().union(*[r["_b"] for r in rows]) if rows else set()
        u = [r for r in rows if not r["duplicate_of"]]
        right = [r for r in rows if r["annotation_right"] == "1"]
        jac = [len(r["_b"] & gtc[s][(r["patch_name"], r["_a"])]) / max(1, len(r["_b"] | gtc[s][(r["patch_name"], r["_a"])])) for r in right] if c != AC else []
        both = len(b & gtb[s])
        row = dict(category=c, model=m, title=v["title"], weights=w, patch_set=s, threshold=v["thr"] if v["thr"] is not None else "", crypts=len(rows), crypts_with_spots=sum(int(r["spots"]) > 0 for r in rows),
                   different_crypts=len(u), touching_frame=sum(r["touches_patch_border"] == "1" for r in rows), right=len(right), false=len(rows) - len(right), annotated=len(gt[s]), missed=len(gt[s]) - len(right),
                   barcodes=len(b), annotated_barcodes=len(gtb[s]), barcodes_in_both=both, share_of_annotated_found=round(both / len(gtb[s]), 4), share_of_found_annotated=round(both / len(b), 4) if b else "",
                   jaccard=round(both / len(b | gtb[s]), 4), same_crypt_jaccard=round(float(np.mean(jac)), 4) if jac else "", spots_per_crypt=round(float(np.mean([int(r["spots"]) for r in rows])), 2) if rows else "",
                   spots_on_tissue_per_crypt=round(float(np.mean([int(r["spots_on_tissue"]) for r in rows])), 2) if rows else "", median_area_um2=round(float(np.median([float(r["area_um2"]) for r in rows])), 0) if rows else "",
                   median_length_um=round(float(np.median([float(r["length_um"]) for r in rows])), 0) if rows else "", longer_than_500_um=sum(float(r["length_um"]) > 500 for r in rows))
        short = [r for r in rows if float(r["length_um"]) <= 500]                          # the same without predicted crypts longer than 500 µm (gaps between villi are long; the limit follows from the training data)
        bs = set().union(*[r["_b"] for r in short]) if short else set()
        c5 = [r for r in rows if not any(x.startswith("Cluster_5:") for x in r["clusters"].split(";"))]          # without crypts that hold a spot of cluster 5 (villus tips in the pictures)
        cb = [r for r in c5 if float(r["length_um"]) <= 500]
        b5, bb = (set().union(*[r["_b"] for r in q]) if q else set() for q in (c5, cb))
        row.update(right_no5=sum(r["annotation_right"] == "1" for r in c5), false_no5=sum(r["annotation_right"] != "1" for r in c5), jaccard_no5=round(len(b5 & gtb[s]) / len(b5 | gtb[s]), 4),
                   right_both=sum(r["annotation_right"] == "1" for r in cb), false_both=sum(r["annotation_right"] != "1" for r in cb), jaccard_both=round(len(bb & gtb[s]) / len(bb | gtb[s]), 4),
                   found_both=round(len(bb & gtb[s]) / len(gtb[s]), 4), right_share_both=round(len(bb & gtb[s]) / len(bb), 4) if bb else "")
        row.update(right_500=sum(r["annotation_right"] == "1" for r in short), false_500=sum(r["annotation_right"] != "1" for r in short), barcodes_500=len(bs), found_500=round(len(bs & gtb[s]) / len(gtb[s]), 4),
                   right_share_500=round(len(bs & gtb[s]) / len(bs), 4) if bs else "", jaccard_500=round(len(bs & gtb[s]) / len(bs | gtb[s]), 4))
        out.append(row)
        t = S.get((c, m, w, {"old_patches": "small_intestine_old_patches_A1", "final_patches": "small_intestine_final_patches_A1", "final_patches_1": "small_intestine_final_patches_1_A1"}[s]))
        if t is not None and (int(t["TP"]), int(t["FP"])) != (len(right), len(rows) - len(right)):
            differ.append((c, m, w, s, len(right), int(t["TP"])))
    order = {"averaged": 0, "best": 1, "last": 2, "reference": 0}
    rank = {}
    for r in out:
        if r["weights"] == "averaged":
            rank[(r["category"], r["model"])] = rank.get((r["category"], r["model"]), 0) + r["jaccard"]
    out.sort(key=lambda r: (r["category"] != AC, -rank.get((r["category"], r["model"]), 9), order[r["weights"]], list(SETS).index(r["patch_set"])))
    with open(SUMMARY / "per_result.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    pm = []
    for (c, m, w) in dict.fromkeys((r["category"], r["model"], r["weights"]) for r in out):
        q = [r for r in out if (r["category"], r["model"], r["weights"]) == (c, m, w)]
        sm = lambda k: sum(r[k] for r in q)                                                                               # noqa: E731
        mn = lambda k: float(np.mean([r[k] for r in q if r[k] != ""])) if any(r[k] != "" for r in q) else float("nan")      # noqa: E731
        pm.append(dict(category=c, model=m, title=q[0]["title"], weights=w, crypts=sm("crypts"), crypts_with_spots=sm("crypts_with_spots"), different_crypts=sm("different_crypts"), right=sm("right"), false=sm("false"), missed=sm("missed"),
                       barcodes_per_set="/".join(str(r["barcodes"]) for r in q), share_of_annotated_found=round(mn("share_of_annotated_found"), 4), share_of_found_annotated=round(mn("share_of_found_annotated"), 4), jaccard=round(mn("jaccard"), 4),
                       same_crypt_jaccard=round(mn("same_crypt_jaccard"), 4) if mn("same_crypt_jaccard") == mn("same_crypt_jaccard") else "", spots_per_crypt=round(mn("spots_per_crypt"), 2), longer_than_500_um=sm("longer_than_500_um"),
                       right_500=sm("right_500"), false_500=sm("false_500"), found_500=round(mn("found_500"), 4), right_share_500=round(mn("right_share_500"), 4), jaccard_500=round(mn("jaccard_500"), 4),
                       right_no5=sm("right_no5"), false_no5=sm("false_no5"), jaccard_no5=round(mn("jaccard_no5"), 4), right_both=sm("right_both"), false_both=sm("false_both"), found_both=round(mn("found_both"), 4),
                       right_share_both=round(mn("right_share_both"), 4), jaccard_both=round(mn("jaccard_both"), 4)))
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
    # ---- SUMMARY.md
    A = [r for r in pm if r["category"] == AC][0]
    n_spot = list(csv.DictReader(open(HERE / "spots" / "spots.csv")))
    L = [f"# Crypts of the small-intestine Visium slide A1: barcodes of every model ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"{len({(c, m) for c, m, *_ in R if c != AC})} models ({len({m for c, m, *_ in R if c not in (AC, 'ensemble')})} trained models, {len({m for c, m, *_ in R if c == 'ensemble'})} ensembles), each with averaged, best and last weights, on three patch sets, and the annotated crypts in the same form: {len(R)} folders, "
         f"{sum(len(v['rows']) for v in R.values()):,} crypts, {sum(int(r['spots']) > 0 for v in R.values() for r in v['rows']):,} with at least one spot. Crypts only. The method is the old one (`old_code/preprocess.py`); what differs is listed in `README.md`.", "",
         f"- **Spots:** {len(n_spot):,} spots on tissue, {sum(r['passes_filter'] == '1' for r in n_spot):,} pass the filter (at least 2,000 counts); only these can belong to a crypt. A spot belongs to a crypt when its circle (65 µm) touches the crypt's outline.",
         "- **Crypts** = predicted crypts at or above each model's own threshold, every patch by itself (a crypt in two overlapping patches counts twice); **different crypts** = copies from overlapping patches of a set counted once.",
         "- **Barcodes found / right:** share of the barcodes of the annotated crypts that also lie in a predicted crypt, and share of the predicted crypts' barcodes that also lie in an annotated crypt (mean of the three patch sets). **Jaccard** = both together. "
         "**Same crypt** = for predicted crypts that match an annotated one, how far the two barcode sets agree. The annotation was made by hand, is not verified by a pathologist and may miss crypts.",
         f"- The annotation itself: {A['crypts']} annotated crypts in the three sets, {A['barcodes_per_set']} barcodes (old / final / final 1), {A['spots_per_crypt']} spots per crypt.", "",
         "## Averaged weights, sorted by the agreement of the barcodes", "",
         "| Model | Crypts (different) | Right / false / missed | Barcodes: old / final / final 1 | Barcodes found | Barcodes right | Jaccard | Same crypt | Spots per crypt | Longer than 500 µm |", "|---|---|---|---|---|---|---|---|---|---|"]
    line = lambda r: (f"| {r['title']} | {r['crypts']} ({r['different_crypts']}) | {r['right']} / {r['false']} / {r['missed']} | {r['barcodes_per_set'].replace('/', ' / ')} | {pc(r['share_of_annotated_found'])} | {pc(r['share_of_found_annotated'])} | "   # noqa: E731
                      f"{f3(r['jaccard'])} | {f3(r['same_crypt_jaccard']) if r['same_crypt_jaccard'] != '' else '–'} | {r['spots_per_crypt']} | {r['longer_than_500_um']} |")
    avg = sorted([r for r in pm if r["weights"] == "averaged"], key=lambda r: -r["jaccard"])
    L += [line(r) for r in avg]
    L += ["", "## Averaged weights, predicted crypts longer than 500 µm left out", "",
          "Gaps between villi are long and can be outlined as crypts. 99 % of the annotated ileum crypts of the training photos are at most 475 to 538 µm long (by donor), so 500 µm follows from the training data. Nothing was removed from the files; `length_um` in `crypts_all.csv` allows the same choice.", "",
          "| Model | Right / false crypts, all | Right / false, at most 500 µm | Barcodes found | Barcodes right | Jaccard (all crypts) |", "|---|---|---|---|---|---|"]
    L += [f"| {r['title']} | {r['right']} / {r['false']} | {r['right_500']} / {r['false_500']} | {pc(r['found_500'])} | {pc(r['right_share_500'])} | **{f3(r['jaccard_500'])}** ({f3(r['jaccard'])}) |" for r in sorted(avg, key=lambda r: -r["jaccard_500"])]
    P = [r for v in R.values() for r in v["rows"]]
    M = [r for r in P if r["category"] != AC and r["weights"] == "averaged"]
    G = [r for r in P if r["category"] == AC]
    has = lambda r, k: any(x.startswith(f"Cluster_{k}:") for x in r["clusters"].split(";"))                                  # noqa: E731
    ri, fa = [r for r in M if r["annotation_right"] == "1"], [r for r in M if r["annotation_right"] != "1"]
    L += ["", "## What the clusters say", "",
          f"Crypts with at least one spot of a cluster (averaged weights, all models together: {len(ri):,} right and {len(fa):,} false predicted crypts). Cluster 5 marks the tips of the villi. "
          "The clusters come from the expression alone.", "",
          "| Cluster | Annotated crypts with it | Right predicted crypts with it | False predicted crypts with it |", "|---|---|---|---|"]
    for k in (0, 2, 4, 5, 8, 9):
        z = lambda q: f"{sum(has(r, k) for r in q):,} of {len(q):,} ({100 * sum(has(r, k) for r in q) / len(q):.0f} %)"          # noqa: E731
        L.append(f"| Cluster_{k} | {z(G)} | {z(ri)} | {z(fa)} |")
    L += ["", "Right / false crypts and agreement of the barcodes (Jaccard) when predicted crypts are left out: longer than 500 µm; with a spot of cluster 5; either. Averaged weights.", "",
          "| Model | All crypts | At most 500 µm | No spot of cluster 5 | Both | Both: barcodes found / right |", "|---|---|---|---|---|---|"]
    for r in sorted(avg, key=lambda r: -r["jaccard_both"]):
        L.append(f"| {r['title']} | {r['right']} / {r['false']} ({f3(r['jaccard'])}) | {r['right_500']} / {r['false_500']} ({f3(r['jaccard_500'])}) | {r['right_no5']} / {r['false_no5']} ({f3(r['jaccard_no5'])}) | "
                 f"{r['right_both']} / {r['false_both']} (**{f3(r['jaccard_both'])}**) | {pc(r['found_both'])} / {pc(r['right_share_both'])} |")
    L += ["", "## Best and last weights (Jaccard of the barcodes; right / false / missed crypts)", "", "| Model | Averaged | `best.pt` | `last.pt` |", "|---|---|---|---|"]
    g = {(r["category"], r["model"], r["weights"]): r for r in pm}
    for r in avg:
        z = lambda w: (lambda q: f"{f3(q['jaccard'])} ({q['right']} / {q['false']} / {q['missed']})")(g[(r["category"], r["model"], w)])                  # noqa: E731
        L.append(f"| {r['title']} | {z('averaged')} | {z('best')} | {z('last')} |")
    L += ["", "## Files", "", "- `per_result.csv`: one row per model, weights and patch set. `per_model.csv`: over the three patch sets. `crypts_all.csv`: every crypt with its barcodes, size, length, flags. `clusters.csv`: clusters of the crypt spots.",
          "- Per result: `../results/<category>/<model>/<weights>/<patch set>/extracted_regions/crypts/` (five files per crypt), `crypts.csv`, `crypts_slide.json`, `barcode_visualizations/`, `patches_with_all_spots/`.",
          f"- Check: right and false crypts here (outlines on the slide) against the scores on the annotation (masks in the patch, `results/benchmark/v3/visium_20261125/scores/scores.csv`): {len(R) - 3 - len(differ)} of {len(R) - 3} results have the same numbers"
          + (f"; the others differ by at most {max(abs(x[4] - x[5]) for x in differ)} crypt(s) at the overlap limit of 0.5." if differ else "."), ""]
    (SUMMARY / "SUMMARY.md").write_text("\n".join(L))
    print(len(out), "rows;", "results whose right / false counts differ from the scores:", len(differ), differ[:5])
    print("\n".join(L[10:36]))


if __name__ == "__main__":
    main()
