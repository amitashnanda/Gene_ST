#!/usr/bin/env python
"""Step 1a: manifest of every training image, with group, domain and native µm/px, plus a scale cross-check.

Usage (env spatial):  python src/preprocessing/training_data/build_manifest.py
Writes dataset/derived/tables/manifest.csv and tables/scale_check.md. Reads only; originals are never written.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from genest import coco, scale, split  # noqa: E402
from genest.config import Log, derived, load_config  # noqa: E402

RUQ_KEY = {"sahoo": "RUQ_sahoo", "im12": "RUQ_im12", "soni": "RUQ_soni", "icc50_hd": "RUQ_icc50_hd",
           "icc50_soni": "RUQ_icc50_soni", "other": "RUQ_other"}
FIELDS = ["uid", "set", "code", "image_id", "file_name", "width", "height", "bytes", "sha256", "n_crypt", "n_gland",
          "stain", "tissue", "domain", "subset", "group", "native_um", "native_how", "ruler_um", "ruler_how"]


def native(cfg, code, subset, group, ruler):
    nat = cfg["scale"]["native"]
    key = RUQ_KEY[subset] if code == "RUQ" else code
    entry = nat[key]
    if entry["um"] == "per_image":
        if ruler[0] is None:
            raise ValueError("per-image scale needed but no structures")
        return round(ruler[0], 4), f"estimate: per-image ({ruler[1]})"
    um = entry["um"][group] if isinstance(entry["um"], dict) else entry["um"]
    return um, entry["how"]


def main():
    cfg = load_config()
    log = Log(cfg, "build_manifest")
    raw = Path(cfg["paths"]["raw"])
    r = cfg["scale"]["ruler"]
    rows = []
    for folder, meta in cfg["sets"].items():
        images, anns, cats = coco.load_source(raw / folder / "_annotations.coco.json")
        mapping = {m["file_name"]: m for m in csv.DictReader(open(raw / folder / "mapping.csv", newline=""))}
        for im in images:
            name = im["file_name"]
            group, subset, stain = split.describe(meta["code"], name)
            stain = stain or meta["stain"]
            polys = defaultdict(list)
            for a in anns[im["id"]]:
                polys[cats[a["category_id"]]].append(np.asarray(a["segmentation"][0], np.float64).reshape(-1, 2))
            ruler = scale.estimate_um_per_px(polys, r["gland_equiv_diameter_um"], r["crypt_width_um"], r["min_glands"])
            um, how = native(cfg, meta["code"], subset, group, ruler)
            domain = ("he_ileum" if meta["tissue"] == "ileum" else "he_colon") if stain == "HE" else "ihc"
            m = mapping[name]
            rows.append(dict(uid=f"{meta['code']}_{im['id']:04d}", set=folder, code=meta["code"], image_id=im["id"],
                             file_name=name, width=im["width"], height=im["height"], bytes=m["bytes"],
                             sha256=m["sha256"], n_crypt=len(polys["Crypt"]), n_gland=len(polys["Gland"]),
                             stain=stain, tissue=meta["tissue"], domain=domain, subset=subset, group=group,
                             native_um=um, native_how=how,
                             ruler_um="" if ruler[0] is None else round(ruler[0], 4), ruler_how=ruler[1]))
        log(f"{folder}: {len(images)} images")
    out = derived(cfg, "tables", "manifest.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    n_c, n_g = sum(r["n_crypt"] for r in rows), sum(r["n_gland"] for r in rows)
    log(f"manifest: {len(rows)} images, Crypt {n_c}, Gland {n_g} -> {out}")
    if (len(rows), n_c, n_g) != (2009, 12066, 21893):
        log("note: these are not the 2,009 images of the study")

    # Cross-check: configured µm/px vs the structure-size ruler (median per set/subset/group).
    by = defaultdict(list)
    for x in rows:
        key = (x["set"], x["subset"], x["group"] if x["code"] == "NCI" else "")
        by[key].append(x)
    md = ["# Scale cross-check: configured µm/px vs structure-size ruler", "",
          "Ruler: median gland equivalent diameter = 107 µm (crypt width 97 µm when an image has < 3 glands). "
          "Ileum glands are smaller (≈70 µm), so the ruler under-reads GTEx; recorded values are used there.", "",
          "| set | subset | group | images | configured µm/px (how) | ruler median | ratio |", "|---|---|---|---|---|---|---|"]
    for (s, sub, g), xs in sorted(by.items()):
        cfg_um = sorted({x["native_um"] for x in xs})
        rul = [float(x["ruler_um"]) for x in xs if x["ruler_um"] != ""]
        med = float(np.median(rul)) if rul else float("nan")
        c = cfg_um[0] if len(cfg_um) == 1 else float("nan")
        cfg_txt = f"{c:.4g}" if len(cfg_um) == 1 else f"per image {min(cfg_um):.3g}–{max(cfg_um):.3g}"
        md.append(f"| {s} | {sub} | {g} | {len(xs)} | {cfg_txt} ({xs[0]['native_how'][:40]}) | {med:.3f} | "
                  f"{c / med if c == c and med == med else float('nan'):.2f} |")
    derived(cfg, "tables", "scale_check.md").write_text("\n".join(md) + "\n")
    log("scale check -> tables/scale_check.md")


if __name__ == "__main__":
    main()
