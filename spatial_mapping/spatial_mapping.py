#!/usr/bin/env python
"""Crypt regions (Top / Mid / Bottom) and Hegemon expression and survival files for the crypts of the GeneST model.

Sections: small intestine A1, B1, C1 (old_patches, final_patches_1) and large intestine A1, A2 (old_patches, final_patches_new), each with the best, averaged
and last weights.

Method, per crypt:
  - spots: the crypt's <patch>_crypt_<id>_spot_barcodes.csv of the crypt analysis (Inference_Analysis, step 3), barcodes found in the section's global h5ad;
  - centreline: the longest path through the skeleton of the largest outline in <prefix>_mask_coords.json (full-resolution slide pixels, as the spots);
  - position of a spot: nearest point of the centreline, as a share of its length;
  - orientation: from the module scores (mean z-score over all spots of the section) of BASE and SURFACE genes at the two end thirds; Top = surface end;
  - regions: Top (position <= 0.33), Bottom (>= 0.67), Mid; Hegemon sample = mean expression of a region's spots (log-normalised values of the h5ad).
The gene lists BASE and SURFACE are those of the colon, for every section. Every crypt file is used, including copies from overlapping patches
and crypts cut by the patch border; spatial_mapping_corrected.py leaves these out.

Inputs (read only):
  ../Inference_Analysis/<section>/results/fm/hibou_l_frozen_raw_rgb/<averaged|best|last>/<patch set>/extracted_regions/crypts/
  ./<global h5ad of the section> (PMID_Small_A1/B1/C1.h5ad, GSE_Large_A1/A2.h5ad: the same spots, genes and log-normalised values as the section's
  Inference_Analysis/<section>/spots/spots_clustered.h5ad)
Outputs: crypt_regions/<section>/results/fm/hibou_l_frozen_raw_rgb/<weights>/<patch set>/region/
  adata1_obs_<prefix>.txt, adata1_df_<prefix>.txt, <prefix>_regions.png        per crypt
  all_crypt_processing_success_summary.txt, all_crypt_processing_failed_summary.txt
  <name>-expr.txt, <name>-survival.txt                                          Hegemon files; name = <SI|LI>_<section>_<patch set>_<weights>
crypt_regions/run_summary.tsv (one row per section, patch set and weights), crypt_regions/logs/.

  cd Gene_ST/spatial_mapping
  env -u PYTHONPATH PYTHONNOUSERSITE=1 /path/to/envs/sc_model/bin/python spatial_mapping.py [--workers 32] [--only <text>] [--redo] [--out DIR]
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from anndata import read_h5ad  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.path import Path as Polygon  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from skimage.draw import polygon2mask  # noqa: E402
from skimage.graph import pixel_graph  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402

HERE = Path(__file__).resolve().parent                                   # Gene_ST/spatial_mapping
IA = HERE.parent / "Inference_Analysis"
MODEL = ("fm", "hibou_l_frozen_raw_rgb")                                 # the final model
WEIGHTS = ("averaged", "best", "last")
# the sections and patch sets; sample name and cell type of the survival file per section
SECTIONS = {
    "small_intestine_A1": dict(short="SI_A1", h5ad="PMID_Small_A1.h5ad", sets=("old_patches", "final_patches_1"), sample_name="small intestine A1", cell_type="small intestine"),
    "small_intestine_B1": dict(short="SI_B1", h5ad="PMID_Small_B1.h5ad", sets=("old_patches", "final_patches_1"), sample_name="small intestine B1", cell_type="small intestine"),
    "small_intestine_C1": dict(short="SI_C1", h5ad="PMID_Small_C1.h5ad", sets=("old_patches", "final_patches_1"), sample_name="small intestine C1", cell_type="small intestine"),
    "large_intestine_A1": dict(short="LI_A1", h5ad="GSE_Large_A1.h5ad", sets=("old_patches", "final_patches_new"), sample_name="large intestine A1", cell_type="large intestine"),
    "large_intestine_A2": dict(short="LI_A2", h5ad="GSE_Large_A2.h5ad", sets=("old_patches", "final_patches_new"), sample_name="large intestine A2", cell_type="large intestine"),
}

# ---------------------------------------------------------------- settings
SAVE_PLOTS = True
BASE = "LGR5 OLFM4 ASCL2 SMOC2 EPHB2 MKI67 TOP2A PCNA".split()
SURFACE = "KRT20 CA1 CA2 SLC26A3 MUC2 TFF3 FABP1 AQP8".split()
CSV_SUFFIX = "_spot_barcodes.csv"

ADATA = None                                                             # the section's global h5ad and module scores, set before the workers start
SCORES = None


# ---------------------------------------------------------------- geometry, scores, pictures
def polygons(obj):
    """Accept a single polygon or nested lists of unequal-length polygons."""
    if isinstance(obj, dict):
        for value in obj.values():
            yield from polygons(value)
    elif isinstance(obj, list) and obj:
        try:
            xy = np.asarray(obj, dtype=float)
        except (TypeError, ValueError):
            xy = None
        if xy is not None and xy.ndim == 2 and xy.shape[1] == 2 and len(xy) >= 3:
            yield xy
        else:
            for part in obj:
                yield from polygons(part)


def area(xy):
    x, y = xy.T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def centerline(json_file):
    poly = max(polygons(json.loads(json_file.read_text())), key=area, default=None)
    if poly is None or not np.isfinite(poly).all() or area(poly) < 100:
        raise ValueError("No valid polygon of at least 100 square pixels")

    origin = np.floor(poly.min(axis=0)) - 30
    shape = (np.ceil(poly.max(axis=0)) + 31 - origin).astype(int)[::-1]
    mask = polygon2mask(tuple(shape), (poly - origin)[:, ::-1])
    graph, nodes = pixel_graph(skeletonize(mask), connectivity=2)
    # fix 2: scipy's dijkstra needs 32-bit indices; scikit-image 0.25 gives 64-bit ones ("Buffer dtype mismatch")
    graph = csr_matrix((graph.data, graph.indices.astype(np.int32), graph.indptr.astype(np.int32)), shape=graph.shape)
    ends = np.flatnonzero(np.diff(graph.indptr) == 1)
    if len(ends) < 2:
        raise ValueError("Fewer than two skeleton endpoints")

    # Find the longest finite shortest path between endpoints.
    distances, pred = dijkstra(graph, directed=False, indices=ends, return_predecessors=True)
    pairs = distances[:, ends]
    pairs[~np.isfinite(pairs)] = -1
    i, j = np.unravel_index(pairs.argmax(), pairs.shape)
    if pairs[i, j] <= 0:
        raise ValueError("No connected pair of endpoints")
    path = [ends[j]]
    while path[-1] != ends[i]:
        path.append(pred[i, path[-1]])
    row, col = np.unravel_index(nodes[path[::-1]], mask.shape)
    return poly, np.column_stack([col, row]) + origin


def module_score(adata, genes):
    present = [gene for gene in genes if gene in adata.var_names]
    if not present:
        raise ValueError(f"Missing all markers in {genes}. Check adata.var_names.")
    x = adata[:, present].to_df().to_numpy(dtype=float)
    sd = x.std(axis=0)
    sd[sd == 0] = 1
    return ((x - x.mean(axis=0)) / sd).mean(axis=1)


def annotate(csv_file, json_file, adata, scores):
    spots = pd.read_csv(csv_file, dtype={"barcode": str}).drop_duplicates("barcode")
    spots = spots.set_index("barcode")
    spots = spots.loc[spots.index.isin(adata.obs_names)]
    if len(spots) < 1:
        raise ValueError(f"Only {len(spots)} unique matching spots (minimum 1 per crypt)")

    obs = adata.obs.loc[spots.index].copy()
    xy = spots[["pixel_x", "pixel_y"]].to_numpy(dtype=float)
    obs["pixel_x_csv"], obs["pixel_y_csv"] = xy.T
    obs["tag_number_csv"] = spots.get("tag_number", np.arange(1, len(obs) + 1))
    obs["cluster_csv"] = spots.get("cluster", obs.get("cluster", ""))
    obs[["base_module_score", "surface_module_score"]] = scores.loc[spots.index]

    poly, line = centerline(json_file)
    dist, nearest = cKDTree(line).query(xy)
    length = np.r_[0, np.linalg.norm(np.diff(line, axis=0), axis=1).cumsum()]
    u = length[nearest] / length[-1]
    obs["crypt_pos_unoriented"] = u
    obs["dist_to_centerline"] = dist
    obs["spot_center_inside_sam"] = Polygon(poly).contains_points(xy)

    a, b = u <= 0.33, u >= 0.67
    if not a.any() or not b.any():
        raise ValueError("One or both ends have no matching spots")
    base = obs["base_module_score"].to_numpy()
    surface = obs["surface_module_score"].to_numpy()
    score = (base[b].mean() - base[a].mean()) + (surface[a].mean() - surface[b].mean())
    if not np.isfinite(score):
        raise ValueError("Non-finite orientation score")
    orientation = "A_top_B_bottom" if score >= 0 else "B_top_A_bottom"
    if score < 0:
        u, line = 1 - u, line[::-1]

    obs["crypt_pos"] = u
    obs["is_top"], obs["is_bottom"] = u <= 0.33, u >= 0.67
    obs["crypt_region"] = np.select([u <= 0.33, u >= 0.67], ["Top", "Bottom"], "Mid")
    return obs, poly, line, orientation, 2 * abs(score)


def save_plot(obs, poly, line, filename):
    """Picture of one crypt: outline, centreline, spots by region."""
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.fill(*poly.T, color="whitesmoke", edgecolor="black")
    ax.plot(*line.T, color="black", lw=2)
    for region, color in zip(["Top", "Mid", "Bottom"], ["#1f77b4", "#e6ac20", "#d62728"]):
        rows = obs[obs.crypt_region == region]
        ax.scatter(rows.pixel_x_csv, rows.pixel_y_csv, s=180, color=color, label=region)
    for row in obs.itertuples():
        ax.text(row.pixel_x_csv, row.pixel_y_csv, str(row.tag_number_csv), color="white", ha="center", va="center", fontsize=8)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- one crypt per task
def one_crypt(job):
    """One crypt file -> ('success', row) or ('failed', row)."""
    csv_file, region = job
    prefix = csv_file.name[:-len(CSV_SUFFIX)]
    mask = csv_file.parent / f"{prefix}_mask_coords.json"
    sam = csv_file.parent / f"{prefix}_sam_coords.json"
    json_file = mask if mask.is_file() else sam
    try:
        if not json_file.is_file():
            raise FileNotFoundError(f"Missing {mask.name} or {sam.name}")
        obs, poly, line, orientation, confidence = annotate(csv_file, json_file, ADATA, SCORES)
        obs_out = region / f"adata1_obs_{prefix}.txt"
        df_out = region / f"adata1_df_{prefix}.txt"
        if SAVE_PLOTS:                                                   # drawn first: a crypt that fails here writes no tables
            save_plot(obs, poly, line, region / f"{prefix}_regions.png")
        obs.to_csv(obs_out, sep="\t")
        ADATA[obs.index, :].to_df().T.to_csv(df_out, sep="\t")
        return "success", [prefix, len(obs), ADATA.n_vars, orientation, confidence, obs_out, df_out, "success"]
    except Exception as error:
        return "failed", [prefix, csv_file, json_file if json_file.exists() else "", str(error)]


# ---------------------------------------------------------------- expression and survival files
def create_hegemon(data_dir, name="adata1", sample_name="slide 1", cell_type="intestine", min_spots=1):
    folder = Path(data_dir)
    pseudo_bulk = {}
    rows = []
    for obs_file in sorted(folder.glob("adata1_obs_*.txt")):
        prefix = obs_file.stem.replace("adata1_obs_", "")
        expr_file = folder / f"adata1_df_{prefix}.txt"
        if not expr_file.exists():
            continue
        obs = pd.read_csv(obs_file, sep="\t", index_col=0)
        expr = pd.read_csv(expr_file, sep="\t", index_col=0)
        common_spots = obs.index.intersection(expr.columns)
        if len(common_spots) < min_spots:
            continue
        obs = obs.loc[common_spots]
        # Calculate regional mean expression
        for region in ["Top", "Mid", "Bottom"]:
            spots = obs.index[obs["crypt_region"] == region]
            if len(spots) == 0:
                continue
            sample = f"{prefix}_{region.lower()}"
            pseudo_bulk[sample] = expr[spots].mean(axis=1)
            rows.append({"ArrayID": sample, "c type": region, "c sample name": sample_name, "c cell type": cell_type})
    if not pseudo_bulk:
        raise ValueError("No eligible crypts found.")
    df = pd.DataFrame(pseudo_bulk)
    df.insert(0, "Name", df.index)
    df.insert(0, "ArrayID", df.index)
    surv = pd.DataFrame(rows)
    df.to_csv(folder / f"{name}-expr.txt", sep="\t", index=False)
    surv.to_csv(folder / f"{name}-survival.txt", sep="\t", index=False)
    return df, surv


# ---------------------------------------------------------------- driver: every section, patch set and weights
OURS = ("adata1_obs_", "adata1_df_", "all_crypt_processing_")


def clean(region):
    """--redo: remove what this script wrote in a region folder (nothing else)."""
    for p in region.iterdir():
        if p.is_file() and (p.name.startswith(OURS) or p.name.endswith(("_regions.png", "-expr.txt", "-survival.txt"))):
            p.unlink()


def main():
    global ADATA, SCORES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--only", default="", help="only runs whose <section>/<weights>/<patch set> contains this text")
    ap.add_argument("--redo", action="store_true", help="run again where a region folder already holds files of this script")
    ap.add_argument("--out", default=str(HERE / "crypt_regions"), help="output folder (default: crypt_regions)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    log_file = out / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log"

    def log(msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        with open(log_file, "a") as fh:
            fh.write(line + "\n")

    log(f"spatial_mapping.py -> {out} ({a.workers} workers; model {'/'.join(MODEL)}; SAVE_PLOTS {SAVE_PLOTS})")
    summary = []
    for sec, cfg in SECTIONS.items():
        runs = []
        for ps in cfg["sets"]:
            for w in WEIGHTS:
                if a.only and a.only not in f"{sec}/{w}/{ps}":
                    continue
                inp = IA / sec / "results" / MODEL[0] / MODEL[1] / w / ps / "extracted_regions" / "crypts"
                region = out / sec / "results" / MODEL[0] / MODEL[1] / w / ps / "region"
                files = sorted(inp.glob(f"*{CSV_SUFFIX}"))
                if not files:
                    raise FileNotFoundError(f"No *{CSV_SUFFIX} files in {inp}")
                if region.is_dir() and any(region.iterdir()):
                    if not a.redo:
                        log(f"skip {sec}/{w}/{ps}: {region} already holds files (--redo to run it again)")
                        continue
                    clean(region)
                region.mkdir(parents=True, exist_ok=True)
                runs.append(dict(sec=sec, ps=ps, w=w, inp=inp, region=region, files=files))
        if not runs:
            continue
        t0 = time.time()
        ADATA = read_h5ad(HERE / cfg["h5ad"])
        if not ADATA.obs_names.is_unique:
            raise ValueError("Expression file contains duplicate spot barcodes")
        SCORES = pd.DataFrame({"base": module_score(ADATA, BASE), "surface": module_score(ADATA, SURFACE)}, index=ADATA.obs_names)
        jobs = [(f, r["region"]) for r in runs for f in r["files"]]
        log(f"{sec}: {cfg['h5ad']} {ADATA.n_obs} spots x {ADATA.n_vars} genes; {len(runs)} runs, {len(jobs)} crypt files")
        res = {}
        with Pool(min(a.workers, len(jobs))) as pool:                    # the workers share ADATA and SCORES (fork)
            for (f, region), (status, row) in zip(jobs, pool.imap(one_crypt, jobs, chunksize=1)):
                res.setdefault(region, {"success": [], "failed": []})[status].append(row)
        for r in runs:
            ok, bad = res[r["region"]]["success"], res[r["region"]]["failed"]
            columns = ["prefix", "n_spots", "n_genes", "orientation", "orientation_confidence", "obs_out", "df_out", "status"]
            pd.DataFrame(ok, columns=columns).to_csv(r["region"] / "all_crypt_processing_success_summary.txt", sep="\t", index=False)
            pd.DataFrame(bad, columns=["prefix", "csv_file", "sam_json_file", "error"]).to_csv(r["region"] / "all_crypt_processing_failed_summary.txt", sep="\t", index=False)
            name = f"{cfg['short']}_{r['ps']}_{r['w']}"
            df, surv = create_hegemon(r["region"], name=name, sample_name=cfg["sample_name"], cell_type=cfg["cell_type"])
            why = Counter(row[3] for row in bad)
            summary.append(dict(section=sec, patch_set=r["ps"], weights=r["w"], crypt_files=len(r["files"]), success=len(ok), failed=len(bad),
                                failure_reasons="; ".join(f"{k}: {v}" for k, v in why.most_common()), hegemon_samples=len(surv),
                                top=int((surv["c type"] == "Top").sum()), mid=int((surv["c type"] == "Mid").sum()), bottom=int((surv["c type"] == "Bottom").sum()),
                                genes=len(df), expr=str((r["region"] / f"{name}-expr.txt").relative_to(out)), survival=str((r["region"] / f"{name}-survival.txt").relative_to(out))))
            log(f"  {sec}/{r['w']}/{r['ps']}: {len(r['files'])} crypts, {len(ok)} done, {len(bad)} failed {dict(why)}; Hegemon {name}: {df.shape[0]} genes x {len(surv)} samples")
        log(f"{sec} finished in {time.time() - t0:.0f} s")
    if summary:
        f = out / "run_summary.tsv"
        new = pd.DataFrame(summary)
        if f.is_file():                                                  # keep the rows of runs not repeated now
            old = pd.read_csv(f, sep="\t")
            keep = ~old.set_index(["section", "patch_set", "weights"]).index.isin(new.set_index(["section", "patch_set", "weights"]).index)
            new = pd.concat([old[keep], new], ignore_index=True)
        order = {s: i for i, s in enumerate(SECTIONS)}
        new = new.sort_values(["section", "patch_set", "weights"], key=lambda c: c.map(order) if c.name == "section" else c)
        new.to_csv(f, sep="\t", index=False)
        log(f"run_summary.tsv: {len(new)} rows")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
