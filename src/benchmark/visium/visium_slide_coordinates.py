#!/usr/bin/env python
"""Slide coordinates of YOLO and DINO-arm results on patch sets with *_coordinates.json. CPU.

yolo/infer.py and dino_yolo_sam/infer_patches.py read only patch_coords.txt, so on patches of the export tool (coordinates in JSON files) their
slide columns and detections_slide.geojson hold patch pixels. This script writes them again from the stored patch
coordinates: slide = corner of the patch + patch pixel x slide pixels per patch pixel. Nothing else in a result changes (predictions, pictures,
counts and scores never depended on it). Called by visium_inference.py for new results; by hand for older ones:

  $PY src/benchmark/visium/visium_slide_coordinates.py [--go]        every YOLO / DINO result of results/*/v3 that still holds patch pixels
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/models"), str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
import patch_sets as ps  # noqa: E402
from yolo.export_visium import read_mapping  # noqa: E402

KEY = "slide_coordinates"


def fix(res, go=True):
    """-> number of instances moved to slide pixels, or None if this result needs nothing (already right, or no patch set of ours)."""
    res = Path(res)
    if res.name not in ps.SETS or res.parts[-4] != "v3" or res.parts[-5] not in ("yolo", "dino_yolo_sam"):
        return None
    rc = yaml.safe_load((res / "run_config.yaml").read_text())
    if KEY in rc or (ps.patches(res.name) / "patch_coords.txt").is_file():
        return None
    m = read_mapping(ps.patches(res.name))
    rows = list(csv.DictReader(open(res / "detections.csv")))
    geo = json.loads((res / "detections_slide.geojson").read_text())
    if not m or any(r["patch"] not in m for r in rows):
        raise RuntimeError(f"{res}: patches without coordinates")
    for r in rows:
        x0, y0, sx, sy = m[r["patch"]]
        if abs(float(r["slide_centroid_x"]) - float(r["centroid_x"])) > 0.11 or abs(float(r["slide_centroid_y"]) - float(r["centroid_y"])) > 0.11:
            raise RuntimeError(f"{res}: slide columns are not patch pixels")
        r["slide_centroid_x"], r["slide_centroid_y"] = round(x0 + float(r["centroid_x"]) * sx, 1), round(y0 + float(r["centroid_y"]) * sy, 1)
    for f in geo["features"]:
        x0, y0, sx, sy = m[f["properties"]["patch"]]
        f["geometry"]["coordinates"] = [[[round(x0 + x * sx, 1), round(y0 + y * sy, 1)] for x, y in ring] for ring in f["geometry"]["coordinates"]]
    if go:
        if rows:
            with open(res / "detections.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        (res / "detections_slide.geojson").write_text(json.dumps(geo))
        with open(res / "run_config.yaml", "a") as fh:
            fh.write(f"{KEY}: 'slide columns and detections_slide.geojson written again from the patches'' coordinates JSON (src/benchmark/visium/visium_slide_coordinates.py)'\n")
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    n = k = 0
    for fam in ("yolo", "dino_yolo_sam"):
        for d in sorted((ROOT / "results" / fam / "v3").glob("*/*/*")):
            if d.parts[-2] in ("best", "last", "averaged") and (d / "run_config.yaml").is_file():
                r = fix(d, a.go)
                if r is not None:
                    n += 1
                    k += r
                    print(d.relative_to(ROOT), r)
    print(f"{n} results, {k} instances" + ("" if a.go else " (listed only; --go writes)"))
