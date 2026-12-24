#!/usr/bin/env python
"""Crypt regions with the direction taken from the tissue; every crypt counts once. Outputs go to their own folder.

Same as spatial_mapping.py (imported): the inputs, BASE and SURFACE, the centreline, the position of a spot along it, the limits 0.33 and 0.67, the mean
expression of a region's spots. Different:
  4  every crypt once: copies from overlapping patches (crypts.csv, duplicate_of) and crypts cut by the patch border (touches_patch_border) are left out;
  5  Top and Bottom from the tissue, not from the expression: the end of the centreline that lies deeper on the region map is the bottom (the rule and the
     maps of step 6 of the crypt analysis: distance to deep tissue minus distance to the lumen side, small = deep). The orientation by expression is kept as
     a column. A direction is called certain when the two ends differ by more than 30 µm in depth (step 6);
  6  crypts without spots at both ends are kept: a crypt gives a sample for every region in which it has spots;
  7  the survival file has the empty columns time and status after ArrayID, as the earlier Hegemon files.
Also: sample names carry section, patch set and weights, so they stay unique across files; the h5ad's own cluster column is called cluster_h5ad.

  cd Gene_ST/spatial_mapping
  env -u PYTHONPATH PYTHONNOUSERSITE=1 /path/to/envs/sc_model/bin/python spatial_mapping_corrected.py [--only small_intestine] [--sets old_patches]
-> crypt_regions_corrected/<section>/<averaged|best|last>/<patch set>/region/
     adata1_obs_<crypt>.txt, adata1_df_<crypt>.txt, <crypt>_regions.png         per crypt used
     <name>_corrected-expr.txt, <name>_corrected-survival.txt                   Hegemon files
     all_crypts.txt       every crypt of the input: used or why not, both orientations, difference in depth
     all_spots.txt        every spot of every crypt: position on the centreline under both orientations (for the comparison of the corrections)
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from anndata import read_h5ad
from matplotlib.path import Path as Polygon
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree

import spatial_mapping as sm

sys.path.insert(0, str(sm.IA / "code_multi"))
from samples import SAMPLES  # noqa: E402  the region maps, their classes and the pixel sizes of step 6

OUT = sm.HERE / "crypt_regions_corrected"
CERTAIN_UM = 30.0                                                         # step 6: the direction is certain above this difference in depth
G = {}                                                                    # per section, set before the workers start: adata, scores, depth map, k, um


def region_map(section):
    """Depth map of a section (slide pixels; small = deep), slide pixels per map pixel, µm per slide pixel: the map and rule of step 6."""
    s = SAMPLES["a1_check" if section == "small_intestine_A1" else section]
    r = s["regions"]
    m = np.load(r["file"]) if str(r["file"]).endswith(".npy") else np.array(Image.open(r["file"]))
    return (nd.distance_transform_edt(~np.isin(m, r["deep"])) - nd.distance_transform_edt(~np.isin(m, r["lumen"]))) * r["k"], r["k"], s["um"]


def depth(xy):
    m, k = G["depth"], G["k"]
    return float(m[min(m.shape[0] - 1, max(0, int(xy[1] / k))), min(m.shape[1] - 1, max(0, int(xy[0] / k)))])


def region(pos):
    return np.select([pos <= 0.33, pos >= 0.67], ["Top", "Bottom"], "Mid")                                       # as spatial_mapping.py


def one_crypt(job):
    """One crypt: spots on the centreline, both orientations; files only for a crypt that is used. -> (row of all_crypts, rows of all_spots)."""
    csv_file, out, use, why = job
    prefix = csv_file.name[:-len(sm.CSV_SUFFIX)]
    row = dict(crypt=prefix, used=int(use), left_out=why)
    try:
        spots = pd.read_csv(csv_file, dtype={"barcode": str}).drop_duplicates("barcode").set_index("barcode")
        spots = spots.loc[spots.index.isin(G["adata"].obs_names)]
        if len(spots) < 1:
            raise ValueError("no spot of the section")
        xy = spots[["pixel_x", "pixel_y"]].to_numpy(dtype=float)
        poly, line = sm.centerline(csv_file.with_name(f"{prefix}_mask_coords.json"))
        dist, nearest = cKDTree(line).query(xy)
        length = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
        u = length[nearest] / length[-1]
        d0, d1 = depth(line[0]), depth(line[-1])                                                                # correction 5: small = deep
        gap, start_top = abs(d0 - d1) * G["um"], d0 > d1                                                        # the shallower end is the top
        s = G["scores"].loc[spots.index]
        a, b, expr_top = u <= 0.33, u >= 0.67, None
        if a.any() and b.any():                                                                                 # the orientation by expression, for comparison
            base, surface = s["base"].to_numpy(), s["surface"].to_numpy()
            expr_top = (base[b].mean() - base[a].mean()) + (surface[a].mean() - surface[b].mean()) >= 0
        pos = u if start_top else 1 - u
        pos_e = np.full(len(u), np.nan) if expr_top is None else (u if expr_top else 1 - u)
        same = "not possible" if expr_top is None else "same" if expr_top == start_top else "opposite"
        row.update(spots=len(u), depth_difference_um=round(gap, 1), certain=int(gap > CERTAIN_UM), orientation_by_expression=same,
                   **{r.lower(): int((region(pos) == r).sum()) for r in ("Top", "Mid", "Bottom")})
        rows = [dict(crypt=prefix, barcode=x, position=round(p, 5), position_by_expression=e if np.isnan(e) else round(e, 5)) for x, p, e in zip(spots.index, pos, pos_e)]
        if use:
            obs = G["adata"].obs.loc[spots.index].rename(columns={"cluster": "cluster_h5ad"}).copy()
            obs["pixel_x_csv"], obs["pixel_y_csv"] = xy.T
            obs["tag_number_csv"], obs["cluster_csv"] = spots["tag_number"], spots["cluster"]
            obs["base_module_score"], obs["surface_module_score"] = s["base"], s["surface"]
            obs["crypt_pos_unoriented"], obs["dist_to_centerline"] = u, dist
            obs["spot_center_inside_sam"] = Polygon(poly).contains_points(xy)
            obs["crypt_pos"], obs["crypt_pos_by_expression"] = pos, pos_e
            obs["is_top"], obs["is_bottom"], obs["crypt_region"] = pos <= 0.33, pos >= 0.67, region(pos)
            sm.save_plot(obs, poly, line if start_top else line[::-1], out / f"{prefix}_regions.png")
            obs.to_csv(out / f"adata1_obs_{prefix}.txt", sep="\t")
            G["adata"][obs.index, :].to_df().T.to_csv(out / f"adata1_df_{prefix}.txt", sep="\t")
        return row, rows
    except Exception as error:
        row.update(used=0, left_out=f"{type(error).__name__}: {error}")
        return row, []


def hegemon(crypts, spots, out, name, cfg):
    """Mean expression per crypt and region (Top, Mid, Bottom with spots) -> <name>-expr.txt and <name>-survival.txt."""
    adata, expr, rows = G["adata"], {}, []
    for c in crypts[crypts.used == 1].itertuples():
        q = spots[spots.crypt == c.crypt]
        reg = region(q.position.to_numpy())
        for r in ("Top", "Mid", "Bottom"):
            b = q.barcode[reg == r]
            if len(b):
                i = f"{name}_{c.crypt}_{r.lower()}"
                expr[i] = np.asarray(adata[b, :].X.mean(axis=0), dtype=float).ravel()
                rows.append({"ArrayID": i, "time": "", "status": "", "c type": r, "c sample name": cfg["sample_name"], "c cell type": cfg["cell_type"],         # correction 7
                             "c direction certain": "yes" if c.certain else "no", "c orientation by expression": c.orientation_by_expression})
    df = pd.DataFrame(expr, index=adata.var_names)
    df.insert(0, "Name", df.index)
    df.insert(0, "ArrayID", df.index)
    surv = pd.DataFrame(rows)
    df.to_csv(out / f"{name}_corrected-expr.txt", sep="\t", index=False)
    surv.to_csv(out / f"{name}_corrected-survival.txt", sep="\t", index=False)
    return surv


def summarise():
    """run_summary.tsv from the files of every finished run."""
    rows = []
    for f in sorted(OUT.glob("*/*/*/region/all_crypts.txt")):
        c = pd.read_csv(f, sep="\t", keep_default_na=False)
        surv = pd.read_csv(next(f.parent.glob("*_corrected-survival.txt")), sep="\t")
        u, n = c[c.used == 1], surv["c type"].value_counts()
        rows.append(dict(section=f.parts[-5], patch_set=f.parts[-3], weights=f.parts[-4], crypts=len(c), copies=int((c.left_out == "copy from an overlapping patch").sum()), border=int((c.left_out == "cut by the patch border").sum()),
                         used=len(u), certain=int(u.certain.astype(float).sum()), same_as_expression=int((u.orientation_by_expression == "same").sum()), opposite=int((u.orientation_by_expression == "opposite").sum()),
                         not_possible=int((u.orientation_by_expression == "not possible").sum()), top=int(n.get("Top", 0)), mid=int(n.get("Mid", 0)), bottom=int(n.get("Bottom", 0))))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "run_summary.tsv", sep="\t", index=False)
    print(s.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="small_intestine", help="sections whose name contains this text (default: the three small-intestine sections)")
    ap.add_argument("--sets", default="old_patches", help="comma-separated patch sets (default: old_patches)")
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    for sec, cfg in sm.SECTIONS.items():
        if a.only not in sec:
            continue
        t0, jobs, runs = time.time(), [], []
        for ps in [p for p in cfg["sets"] if p in a.sets.split(",")]:
            for w in sm.WEIGHTS:
                src = sm.IA / sec / "results" / sm.MODEL[0] / sm.MODEL[1] / w / ps
                out = OUT / sec / w / ps / "region"
                if out.is_dir() and any(out.iterdir()):
                    print(f"skip {sec}/{w}/{ps}: {out} already holds files")
                    continue
                out.mkdir(parents=True, exist_ok=True)
                t = pd.read_csv(src / "crypts.csv", dtype={"duplicate_of": str}).fillna({"duplicate_of": ""})
                why = {f"{r.patch_name.rsplit('.', 1)[0]}_crypt_{r.crypt_id}": "copy from an overlapping patch" if r.duplicate_of else "cut by the patch border" if int(r.touches_patch_border) else ""
                       for r in t.itertuples()}                                                                 # correction 4
                files = sorted((src / "extracted_regions" / "crypts").glob(f"*{sm.CSV_SUFFIX}"))
                here = [(f, out, not why[f.name[:-len(sm.CSV_SUFFIX)]], why[f.name[:-len(sm.CSV_SUFFIX)]]) for f in files]
                runs.append((ps, w, out, len(jobs), len(jobs) + len(here)))
                jobs += here
        if not jobs:
            continue
        adata = read_h5ad(sm.HERE / cfg["h5ad"])
        G.update(adata=adata, scores=pd.DataFrame({"base": sm.module_score(adata, sm.BASE), "surface": sm.module_score(adata, sm.SURFACE)}, index=adata.obs_names))
        G["depth"], G["k"], G["um"] = region_map(sec)
        with Pool(min(a.workers, len(jobs))) as pool:
            res = pool.map(one_crypt, jobs, chunksize=1)
        for ps, w, out, i, j in runs:
            crypts = pd.DataFrame([r for r, _ in res[i:j]])
            spots = pd.DataFrame([x for _, s in res[i:j] for x in s])
            crypts.to_csv(out / "all_crypts.txt", sep="\t", index=False)
            spots.to_csv(out / "all_spots.txt", sep="\t", index=False)
            hegemon(crypts, spots, out, f"{cfg['short']}_{ps}_{w}", cfg)
        print(f"{sec}: {len(jobs)} crypts, {time.time() - t0:.0f} s", flush=True)
    summarise()


if __name__ == "__main__":
    main()
