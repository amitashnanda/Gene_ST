#!/usr/bin/env python
"""Step 1b: crypt/gland-balanced group split (train / val).

Usage (env spatial):  python src/preprocessing/training_data/make_split.py
Reads tables/manifest.csv. Writes tables/split.csv, tables/split_groups.json, tables/split_report.md.
Optional setting split.force_train_groups: named validation groups go to training AFTER the deterministic
search; the searched choice is kept in split_groups.json as "searched_val_groups".
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import split  # noqa: E402
from genest.config import Log, derived, load_config, write_json  # noqa: E402


def group_counts(rows):
    g = defaultdict(lambda: np.zeros(4))
    for r in rows:
        g[r["group"]] += [1, int(r["n_crypt"]), int(r["n_gland"]), int(r["stain"] == "HE")]
    keys = sorted(g)
    return keys, np.array([g[k] for k in keys])


def main():
    cfg = load_config()
    sc = cfg["split"]
    log = Log(cfg, "make_split")
    rows = list(csv.DictReader(open(derived(cfg, "tables", "manifest.csv"), newline="")))
    by_code = defaultdict(list)
    for r in rows:
        by_code[r["code"]].append(r)
    kw = dict(target=sc["target_val_share"], w_img=sc["image_weight"], exhaustive_max=sc["exhaustive_max_groups"],
              n_samples=sc["random_samples"], seed=sc["seed"])
    val_groups, notes = {}, {}

    # Searched folders.
    searches = {
        "NCI": (by_code["NCI"], None),
        "GTEX": (by_code["GTX"] + by_code["GT2"],
                 lambda b, s: b.sum(1) <= b.shape[1] - sc["ileum_min_train_donors"]),
        "UTP": (by_code["UTP"], None),
        "DVS": (by_code["DVS"], lambda b, s: s[:, 3] >= sc["dataverse_min_he_cores_val"]),
    }
    for name, (rs, constraint) in searches.items():
        if not rs:                                                      # a source that is not in the settings
            val_groups[name], notes[name] = [], "not in the settings"
            continue
        keys, cnt = group_counts(rs)
        sel, score, method = split.choose_val_groups(keys, cnt, constraint=constraint, **kw)
        val_groups[name] = sel
        notes[name] = f"{len(keys)} groups; {method}; best score {score:.4f}"
        log(f"{name}: val groups {sel} ({notes[name]})")

    # Fixed folders.
    val_groups["RUQ"] = ["soni"]
    notes["RUQ"] = "fixed: Soni CZI crops -> val; Sahoo crops + im12 (pixels shared with BooleanLab), ICC50 photos, other crops -> train"
    val_groups["BLB"] = []
    notes["BLB"] = "fixed: all training"

    # forced training groups (applied after the search; the search itself is unchanged).
    searched = {k: list(v) for k, v in val_groups.items()}
    for name, groups in (sc.get("force_train_groups") or {}).items():
        moved = [g for g in groups if g in val_groups[name]]
        assert moved == list(groups), f"force_train_groups {name}: {groups} not all in the searched val groups {val_groups[name]}"
        val_groups[name] = [g for g in val_groups[name] if g not in groups]
        notes[name] += f"; then {moved} moved to training (forced groups)"
        log(f"{name}: forced to training: {moved}; val groups now {val_groups[name]}")

    pool = {"NCI": "NCI", "GTX": "GTEX", "GT2": "GTEX", "UTP": "UTP", "DVS": "DVS", "RUQ": "RUQ", "BLB": "BLB"}
    for r in rows:
        r["split"] = "val" if r["group"] in val_groups[pool[r["code"]]] else "train"
    with open(derived(cfg, "tables", "split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["uid", "set", "group", "domain", "stain", "split"])
        for r in rows:
            w.writerow([r["uid"], r["set"], r["group"], r["domain"], r["stain"], r["split"]])
    write_json(derived(cfg, "tables", "split_groups.json"), {"val_groups": val_groups, "searched_val_groups": searched,
                                                             "notes": notes, "config": sc})

    # Report.
    def tally(rs):
        return np.array([[1, int(r["n_crypt"]), int(r["n_gland"])] for r in rs]).sum(0) if rs else np.zeros(3, int)

    md = ["# Train / validation split (whole groups, crypt/gland-balanced)", "",
          "Target: validation holds ≈20 % of the crypts and ≈20 % of the glands of every splittable folder.", "",
          "## Per folder", "", "| folder | validation groups | how chosen | val images (share) | val crypts (share) | "
          "val glands (share) |", "|---|---|---|---|---|---|"]
    for name, codes in [("Normal-Colon-In-House", ["NCI"]), ("raw_unique_final_method2", ["RUQ"]),
                        ("Normal-Colon-In-House-BooleanLab", ["BLB"]), ("GTEX + GTEX-2", ["GTX", "GT2"]),
                        ("unitopath-public", ["UTP"]), ("Dataverse", ["DVS"])]:
        rs = [r for r in rows if r["code"] in codes]
        if not rs:
            continue
        tot, val = tally(rs), tally([r for r in rs if r["split"] == "val"])
        pk = pool[codes[0]]
        md.append(f"| {name} | {', '.join(val_groups[pk]) or '—'} | {notes[pk]} | "
                  + " | ".join(f"{int(v):,} ({v / t:.1%})" for v, t in zip(val, tot)) + " |")
    md += ["", "## Totals", "", "| split | images | crypts | glands | crypt fraction of outlines |", "|---|---|---|---|---|"]
    n_all = tally(rows)
    for s in ("train", "val"):
        t = tally([r for r in rows if r["split"] == s])
        md.append(f"| {s} | {int(t[0]):,} ({t[0] / len(rows):.1%}) | {int(t[1]):,} ({t[1] / n_all[1]:.1%}) | "
                  f"{int(t[2]):,} ({t[2] / n_all[2]:.1%}) | {t[1] / (t[1] + t[2]):.1%} |")
    md += ["", "## Validation per domain", "", "| domain | images | crypts | glands | independent groups |",
           "|---|---|---|---|---|"]
    for d in ("he_ileum", "he_colon", "ihc"):
        rs = [r for r in rows if r["split"] == "val" and r["domain"] == d]
        t = tally(rs)
        ng = len({(r["code"], r["group"]) for r in rs})
        md.append(f"| {d} | {int(t[0])} | {int(t[1])} | {int(t[2])} | {ng} |")
    he_train = sum(1 for r in rows if r["split"] == "train" and r["stain"] == "HE")
    n_train = sum(1 for r in rows if r["split"] == "train")
    md += ["", f"Training H&E images: {he_train} of {n_train}; listed twice in `lists/train_he2x.txt`, "
               f"so H&E is {2 * he_train / (n_train + he_train):.1%} of each epoch."]
    derived(cfg, "tables", "split_report.md").write_text("\n".join(md) + "\n")
    log("\n".join(md))


if __name__ == "__main__":
    main()
