#!/usr/bin/env python
"""Role of every image: segmentation train / segmentation val / DINOv3 pool (ssl) / external validation (extval).

  python src/models/dino_yolo_sam/data/make_split.py                 computes the split and prints the report; WRITES NOTHING
  python src/models/dino_yolo_sam/data/make_split.py --write         also writes the tables below (env spatial; a few seconds)

Design:
* split.full_seg_sets (raw_unique_final_method2, Normal-Colon-In-House): ALL images for segmentation;
* split.half_sets (Normal-Colon-In-House-BooleanLab): half of the images for segmentation, half for the DINOv3 pool;
* every other set (GTEX, GTEX-2, unitopath-public, Dataverse): ALL images for the DINOv3 pool.

How it is done:
* seg_val = whole tissue groups (split.val_groups). They must be exactly the validation photos that the data protocol
  (v3: 245 photos) has in the segmentation sets; the script stops if they are not. No image of these groups is in
  seg_train or in the pool, so validation tissue is never seen in any training stage. Every other image of a full
  segmentation set is seg_train.
* a half set is divided IMAGE-wise, stratified by (tissue group, subset): every stratum gives the same share to
  seg_train, so the segmentation half and the pool half both contain every slide piece.
  Sharing a tissue group between seg_train and the pool leaks nothing (the pool has no labels).
* of split.search_draws random stratified divisions the one whose seg_train share of crypts and of glands is closest to
  its share of images is kept (deterministic: seed).
* other sets: their protocol validation photos get the role 'extval' (labels kept for evaluation only). They are in
  the pool list 'ssl_all' (all other images go to the pool) and left out of 'ssl_strict'.

--write writes <derived>/tables/split.csv, split_report.md, split_info.json and a line in <derived>/logs/make_split.log.
"""
import argparse
import math
import zlib
from collections import Counter, defaultdict
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))              # common, canvas, reinhard_old
from common import Log, derived, load_config, manifest, md_table, val_all, write_csv, write_json

CFG = load_config()
SP = CFG["split"]


def largest_remainder(sizes, total):
    """Integer quotas proportional to `sizes` that sum to `total`."""
    n = sum(sizes)
    raw = [total * s / n for s in sizes]
    q = [int(math.floor(x)) for x in raw]
    order = sorted(range(len(sizes)), key=lambda i: (raw[i] - q[i], sizes[i], -i), reverse=True)
    for i in order[: total - sum(q)]:
        q[i] += 1
    assert sum(q) == total and all(a <= b for a, b in zip(q, sizes))
    return q


def halve(code, rest, n_train, log):
    """uids of `rest` that go to seg_train: stratified, best crypt / gland balance of the random draws."""
    strata = defaultdict(list)
    for r in sorted(rest, key=lambda r: r["uid"]):
        strata[tuple(r[k] for k in SP["strata"])].append(r)
    keys = sorted(strata)
    quotas = largest_remainder([len(strata[k]) for k in keys], n_train)
    target = n_train / len(rest)
    nc = {k: np.array([int(r["n_crypt"]) for r in strata[k]]) for k in keys}
    ng = {k: np.array([int(r["n_gland"]) for r in strata[k]]) for k in keys}
    tot_c, tot_g = sum(int(v.sum()) for v in nc.values()), sum(int(v.sum()) for v in ng.values())
    best = None
    for d in range(int(SP["search_draws"])):
        rng = np.random.default_rng([int(SP["seed"]), zlib.crc32(code.encode()), d])
        picks, c, g, local = {}, 0, 0, 0.0
        for k, q in zip(keys, quotas):
            idx = np.sort(rng.permutation(len(strata[k]))[:q])
            picks[k] = idx
            ck, gk = int(nc[k][idx].sum()), int(ng[k][idx].sum())
            c, g = c + ck, g + gk
            share = q / len(strata[k])
            if nc[k].sum() >= 20:                      # within-stratum balance, weighted by the stratum's size
                local += abs(ck / nc[k].sum() - share) * len(strata[k])
            if ng[k].sum() >= 20:
                local += abs(gk / ng[k].sum() - share) * len(strata[k])
        score = abs(c / tot_c - target) + abs(g / tot_g - target) + 0.25 * local / len(rest)
        if best is None or score < best[0]:
            best = (score, d, picks, c / tot_c, g / tot_g)
    score, d, picks, cs, gs = best
    log(f"{code}: {len(keys)} strata, seg_train {n_train}/{len(rest)} images ({target:.1%}); kept draw {d}: "
        f"crypt share {cs:.1%}, gland share {gs:.1%}")
    uids = {strata[k][i]["uid"] for k in keys for i in picks[k]}
    table = [{"set": code, "stratum": " / ".join(k), "images": len(strata[k]), "seg_train": q,
              "ssl": len(strata[k]) - q} for k, q in zip(keys, quotas)]
    return uids, table, {"draw": d, "score": score, "crypt_share": cs, "gland_share": gs, "image_share": target}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true", help="write the tables (without it the split is only computed and printed)")
    a = ap.parse_args()
    out = derived(CFG, "tables")
    log = Log(derived(CFG, "logs", "make_split.log") if a.write else None)
    rows = manifest(CFG)
    n_val = sum(r["protocol_split"] == "val" for r in rows)
    if n_val != int(CFG["protocol"]["val_images"]):
        raise SystemExit(f"the protocol tables hold {n_val} validation photos, config.yaml says {CFG['protocol']['val_images']}")
    by = defaultdict(list)
    for r in rows:
        by[r["code"]].append(r)
    half, full, val_groups = set(SP["half_sets"]), set(SP.get("full_seg_sets", [])), SP["val_groups"]
    if half & full:
        raise SystemExit(f"sets in both half_sets and full_seg_sets: {sorted(half & full)}")
    role, strata_tab, info = {}, [], {"seed": SP["seed"], "search_draws": SP["search_draws"], "sets": {}}
    for code in sorted(by):
        rs = by[code]
        if code not in half and code not in full:
            for r in rs:
                role[r["uid"]] = "extval" if r["protocol_split"] == "val" else "ssl"
            continue
        val = [r for r in rs if r["group"] in val_groups.get(code, [])]
        rest = [r for r in rs if r["group"] not in val_groups.get(code, [])]
        # the validation groups of a segmentation set must be exactly the protocol's validation photos of that set:
        # a protocol validation photo in training would make every score of the 245 photos invalid
        wrong = [r["uid"] for r in val if r["protocol_split"] != "val"] + [r["uid"] for r in rest if r["protocol_split"] == "val"]
        if wrong:
            raise SystemExit(f"{code}: split.val_groups {val_groups.get(code, [])} are not the protocol's validation photos of this "
                             f"set ({len(wrong)} images differ, e.g. {wrong[:3]}); validation groups of the protocol: "
                             f"{sorted({r['group'] for r in rs if r['protocol_split'] == 'val'})}")
        if code in full:                                # everything for segmentation: validation groups, rest = train
            for r in val:
                role[r["uid"]] = "seg_val"
            for r in rest:
                role[r["uid"]] = "seg_train"
            cnt_s = Counter(" / ".join(r[k] for k in SP["strata"]) for r in rest)
            strata_tab += [{"set": code, "stratum": k, "images": n, "seg_train": n, "ssl": 0} for k, n in sorted(cnt_s.items())]
            for g in sorted({r["group"] for r in val}):
                strata_tab.append({"set": code, "stratum": f"{g} (whole group)", "images": sum(r["group"] == g for r in val),
                                   "seg_val": sum(r["group"] == g for r in val)})
            info["sets"][code] = {"rule": "all for segmentation", "images": len(rs), "seg": len(rs), "seg_val": len(val),
                                  "seg_train": len(rest), "ssl": 0, "image_share": 1.0, "crypt_share": 1.0,
                                  "gland_share": 1.0, "draw": "-"}
            log(f"{code}: all {len(rs)} images for segmentation ({len(rest)} train, {len(val)} validation)")
            continue
        n_seg = int(math.floor(len(rs) * float(SP["seg_share"]) + 0.5))
        n_train = n_seg - len(val)
        if not 0 < n_train < len(rest):
            raise SystemExit(f"{code}: segmentation half {n_seg} cannot hold {len(val)} validation images")
        uids, tab, inf = halve(code, rest, n_train, log)
        strata_tab += tab
        for g in sorted({r["group"] for r in val}):
            strata_tab.append({"set": code, "stratum": f"{g} (whole group)", "images": sum(r["group"] == g for r in val),
                               "seg_val": sum(r["group"] == g for r in val)})
        info["sets"][code] = {"rule": "half / half", **inf, "images": len(rs), "seg": n_seg, "seg_val": len(val),
                              "seg_train": n_train, "ssl": len(rs) - n_seg}
        for r in val:
            role[r["uid"]] = "seg_val"
        for r in rest:
            role[r["uid"]] = "seg_train" if r["uid"] in uids else "ssl"

    cols = ["uid", "set", "code", "group", "subset", "stain", "tissue", "domain", "protocol_split", "role", "n_crypt",
            "n_gland", "width", "height", "native_um", "file_name"]
    for r in rows:
        r["role"] = role[r["uid"]]
    rows.sort(key=lambda r: r["uid"])
    leak = [r["uid"] for r in rows if (r["protocol_split"] == "val") != (r["role"] in ("seg_val", "extval"))]
    if leak:                                             # cannot happen after the checks above; kept as the last line of defence
        raise SystemExit(f"{len(leak)} images are validation in the protocol but not in this split, or the reverse: {leak[:5]}")
    if a.write:
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "split.csv", rows, cols)

    # ---- report
    def cnt(sel):
        return len(sel), sum(int(r["n_crypt"]) for r in sel), sum(int(r["n_gland"]) for r in sel)

    tab = []
    for code in sorted(by):
        row = {"set": f"{by[code][0]['set']} ({code})", "stain": "/".join(sorted({r['stain'] for r in by[code]})),
               "images": len(by[code])}
        for ro in ("seg_train", "seg_val", "ssl", "extval"):
            n, c, g = cnt([r for r in by[code] if r["role"] == ro])
            row[ro] = f"{n} ({c} / {g})" if n else "-"
        tab.append(row)
    tot = {"set": "**total**", "stain": "", "images": len(rows)}
    for ro in ("seg_train", "seg_val", "ssl", "extval"):
        n, c, g = cnt([r for r in rows if r["role"] == ro])
        tot[ro] = f"{n} ({c} / {g})"
    tab.append(tot)
    n_ssl, n_ext = sum(r["role"] == "ssl" for r in rows), sum(r["role"] == "extval" for r in rows)
    pool = Counter((r["code"], r["stain"]) for r in rows if r["role"] in ("ssl", "extval"))
    strict = Counter((r["code"], r["stain"]) for r in rows if r["role"] == "ssl")
    md = ["# dino_yolo_sam split (make_split.py)\n",
          f"Seed {SP['seed']}; {SP['search_draws']} stratified draws for a halved set. Cells: images (crypts / glands).\n",
          md_table(tab, ["set", "stain", "images", "seg_train", "seg_val", "ssl", "extval"]), "",
          "- **seg_train / seg_val:** segmentation (YOLO26-seg training and its validation).",
          "- **ssl:** DINOv3 pool (no labels used).",
          f"- **extval:** validation photos of the other sets (protocol {CFG['protocol']['name']}); labels kept for evaluation only.",
          f"- **Pool lists:** `ssl_all` = ssl + extval = {n_ssl + n_ext} images; "
          f"`ssl_strict` = ssl only = {n_ssl} images (none of the {n_val} validation photos).",
          f"- **Validation lists:** `seg_val` = {sum(r['role'] == 'seg_val' for r in rows)} images; `{val_all(CFG)}` = seg_val + "
          f"extval = {n_val} images (the validation set of protocol {CFG['protocol']['name']}, the photos every model is "
          "scored on).\n",
          "## Segmentation sets\n",
          md_table([{"set": k, **{a: (f"{b:.1%}" if isinstance(b, float) and a.endswith('share') else b)
                                  for a, b in v.items() if a != 'score'}} for k, v in info["sets"].items()],
                   ["set", "rule", "images", "seg", "seg_train", "seg_val", "ssl", "image_share", "crypt_share",
                    "gland_share", "draw"]),
          "\n(image / crypt / gland share = seg_train's part of the images that are not validation groups.)\n",
          "## Strata\n", md_table(strata_tab, ["set", "stratum", "images", "seg_train", "ssl", "seg_val"]), "",
          "## DINOv3 pool by set and stain\n",
          md_table([{"set": c, "stain": s, "ssl_all": n, "ssl_strict": strict.get((c, s), 0)}
                    for (c, s), n in sorted(pool.items())], ["set", "stain", "ssl_all", "ssl_strict"]), ""]
    info["roles"] = dict(Counter(role.values()))
    info["protocol"] = dict(CFG["protocol"])
    if a.write:
        (out / "split_report.md").write_text("\n".join(md) + "\n")
        write_json(out / "split_info.json", info)
        log(f"roles: {info['roles']} -> {out / 'split.csv'}")
    else:
        log(f"roles: {info['roles']} (nothing written: add --write)")
    print("\n".join(md))


if __name__ == "__main__":
    main()
