#!/usr/bin/env python
"""Step 5: checks of the finished output. CPU, env sc_model (anndata, shapely) for --files, env spatial (pycocotools, cv2) for --masks and --positions.
A copy of small_intestine_A1/code/check_outputs.py with the sample's values: samples of at most 100 results / 400 crypts (fewer when a slide has fewer), the gene number of
step 1 instead of A1's 15,684, and --positions (A1's one-off check as a step).

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 <env spatial python>  code_multi/check_outputs.py --masks       outlines on the slide against the predicted masks (300 random crypts)
   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 <env spatial python>  code_multi/check_outputs.py --positions   every patch against the slide cut at its position (and shrunk to the patch size)
   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 <env sc_model python> code_multi/check_outputs.py --files       every crypt: the spots by a second rule; 400 random crypts: h5ad, CSV and JSON agree"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np

from common import DATA, RESULTS, ROOT, SAMPLE, SETS, SLIDE, SPOTS, patch_infos, to_patch

random.seed(0)


def positions():
    """Each patch file against the slide cut at the patch's position (area-averaged to the patch size when the patch was exported smaller)."""
    import cv2
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    slide = np.asarray(Image.open(SLIDE).convert("RGB"))
    for s in SETS:
        info = patch_infos(s)
        same, near, mad = [], [], []
        for name, i in info.items():
            p = np.asarray(Image.open(SETS[s]["dir"] / name).convert("RGB")).astype(np.int16)
            c = slide[i["wsi_ymin"]:i["wsi_ymax"], i["wsi_xmin"]:i["wsi_xmax"]]
            if c.shape[:2] != p.shape[:2]:
                c = cv2.resize(c, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_AREA)
            d = np.abs(p - c.astype(np.int16)).max(2)
            same.append(float((d == 0).mean()))
            near.append(float((d <= 2).mean()))
            mad.append(float(d.mean()))
        print(f"{s}: {len(info)} patches against {SLIDE.name}: identical pixels {100 * min(same):.2f} to {100 * max(same):.2f} %, within 2 grey levels {100 * min(near):.2f} to {100 * max(near):.2f} %, "
              f"mean difference at most {max(mad):.2f}")


def masks():
    import cv2
    from pycocotools import mask as mu
    cv2.setNumThreads(1)
    R = [p for p in RESULTS.glob("*/*/*/*/crypts_slide.json") if p.parts[-5] != "annotation"]
    from scipy.ndimage import binary_fill_holes
    ious, filled, n = [], [], 0
    for p in random.sample(R, min(100, len(R))):
        J = json.loads(p.read_text())
        thr = J["threshold_crypt"]
        P = [x for x in json.loads((ROOT / J["source"]).read_text()) if x["category_id"] == 1 and x["score"] >= thr]
        D = [(q, d) for q in J["patches"] for d in q["detections"]]
        for q, d in random.sample(D, min(3, len(D))):
            i = q["patch_info"]
            m = np.zeros((i["output_height"], i["output_width"]), np.uint8)
            cv2.fillPoly(m, [np.round(np.array(to_patch(x, i))).astype(np.int32) for x in d["segmentation_wsi"]], 1)
            cand = [x for x in P if x["patch"] == q["patch_name"] and abs(x["score"] - d["confidence"]) < 1e-5]
            r = mu.encode(np.asfortranarray(m))
            best = max(float(mu.iou([r], [{"size": x["segmentation"]["size"], "counts": x["segmentation"]["counts"].encode() if isinstance(x["segmentation"]["counts"], str) else x["segmentation"]["counts"]}], [0])[0][0]) for x in cand)
            ious.append(best)
            f = [binary_fill_holes(mu.decode({"size": x["segmentation"]["size"], "counts": x["segmentation"]["counts"].encode() if isinstance(x["segmentation"]["counts"], str) else x["segmentation"]["counts"]})) for x in cand]
            filled.append(max(float((m.astype(bool) & y).sum() / max(1, (m.astype(bool) | y).sum())) for y in f))
            n += 1
    print(f"{n} random crypts of {min(100, len(R))} results: overlap of the outline drawn back into the patch with the predicted mask: median {np.median(ious):.4f}, lowest {min(ious):.4f} (below 0.98: {sum(x < 0.98 for x in ious)}); with the holes of the mask filled, as an outer border does: median {np.median(filled):.4f}, lowest {min(filled):.4f}")


def files():
    import anndata
    import pandas as pd
    from shapely.geometry import MultiPoint, Point, Polygon
    from shapely.ops import unary_union
    from shapely.validation import make_valid
    S = pd.read_csv(SPOTS / "spots.csv", index_col=0)
    ok = S[S["passes_filter"] == 1]
    xy, names = ok[["pixel_x", "pixel_y"]].to_numpy(float), np.array(ok.index)
    radius = json.loads((DATA / "spatial" / "scalefactors_json.json").read_text())["spot_diameter_fullres"] / 2
    pos = pd.read_csv(DATA / "spatial" / "tissue_positions_list.csv", header=None, index_col=0)
    print("spot positions in spots.csv equal to tissue_positions_list.csv:", bool((pos.loc[S.index, [5, 4]].to_numpy() == S[["pixel_x", "pixel_y"]].to_numpy()).all()), "| radius", round(radius, 2), "px")
    n = same = extra = missing = 0
    every = []
    for p in sorted(RESULTS.glob("*/*/*/*/crypts_slide.json")):
        J = json.loads(p.read_text())
        rows = {(r["patch_name"], int(r["crypt_id"])): r for r in csv.DictReader(open(p.parent / "crypts.csv"))}
        for q in J["patches"]:
            for d in q["detections"]:
                r = rows[(q["patch_name"], d["detection_id"])]
                g = [Polygon(x) for x in d["segmentation_wsi"] if len(x) >= 3]
                g = unary_union([x if x.is_valid else make_valid(x) for x in g])
                b = g.bounds
                k = np.where((xy[:, 0] >= b[0] - radius) & (xy[:, 0] <= b[2] + radius) & (xy[:, 1] >= b[1] - radius) & (xy[:, 1] <= b[3] + radius))[0]
                two = {names[i] for i in k if g.distance(Point(xy[i])) <= radius}
                one = set(r["barcodes"].split(";")) - {""}
                n += 1
                same += one == two
                extra += len(one - two)
                missing += len(two - one)
                if one:
                    every.append((p.parent, q["patch_name"], d["detection_id"], one, d["segmentation_wsi"]))
    print(f"{n:,} crypts: same spots by the distance rule {same:,}; spots only by the circle rule {extra}, only by the distance rule {missing} (the circle is drawn with 64 corners, so it is a hair smaller)")
    bad = 0
    ng = anndata.read_h5ad(SPOTS / "spots_clustered.h5ad", backed="r").n_vars
    k400 = min(400, len(every))
    for d, patch, k, one, seg in random.sample(every, k400):
        f = d / "extracted_regions" / "crypts" / f"{Path(patch).stem}_crypt_{k}"
        a = anndata.read_h5ad(f"{f}_adata.h5ad")
        c = pd.read_csv(f"{f}_spot_barcodes.csv")
        good = (set(a.obs_names) == one and list(c["barcode"]) == list(a.obs_names) and list(c["tag_number"]) == list(range(1, len(a) + 1)) == list(a.obs["tag_number"]) and a.n_vars == ng and a.X.sum() > 0
                and np.array_equal(c[["pixel_x", "pixel_y"]].to_numpy(), a.obsm["spatial"]) and list(c["cluster"]) == list(a.obs["cluster"].astype(str)) and json.loads(Path(f"{f}_mask_coords.json").read_text()) == seg
                and Path(f"{f}_extracted.png").stat().st_size > 20000 and Path(f"{f}_scanpy.png").stat().st_size > 5000 and SAMPLE in a.uns["spatial"])
        bad += not good
    print(f"{k400} random crypts: h5ad, barcode table, outline file and pictures agree for {k400 - bad}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masks", action="store_true")
    ap.add_argument("--files", action="store_true")
    ap.add_argument("--positions", action="store_true")
    a = ap.parse_args()
    if a.masks:
        masks()
    if a.files:
        files()
    if a.positions:
        positions()
