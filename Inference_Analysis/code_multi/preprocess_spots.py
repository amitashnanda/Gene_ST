#!/usr/bin/env python
"""Step 1: the Visium spots of the sample, quality filter and clusters. 
Total counts >= 2,000 per spot, genes in >= 10 spots, 4,000 variable genes (seurat_v3), normalize_total, log1p, PCA, neighbours, UMAP, Leiden 0.7.
Every Leiden cluster is named Cluster_<k>.

   IA_SAMPLE=<sample> /path/to/envs/sc_model/bin/python code_multi/preprocess_spots.py
-> <sample>/spots/spots_clustered.h5ad, spots/spots.csv (all spots on tissue, with the filter's outcome), spots/plots_output/*.png. CPU, about one minute."""
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402
import seaborn as sns  # noqa: E402

from common import DATA, SAMPLE, SPOTS  # noqa: E402

warnings.filterwarnings("ignore")
PLOTS = SPOTS / "plots_output"
DPI = 300


def main():
    t0 = time.time()
    PLOTS.mkdir(parents=True, exist_ok=True)
    # Load 10x Visium spatial transcriptomics dataset
    adata = sc.read_visium(DATA, count_file="filtered_feature_bc_matrix.h5")
    assert list(adata.uns["spatial"]) == [SAMPLE], list(adata.uns["spatial"])
    # Compute quality control metrics
    adata.var_names_make_unique()
    adata.var["MT"] = adata.var_names.str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["MT"], inplace=True)
    fig, axs = plt.subplots(1, 4, figsize=(15, 4))
    sns.histplot(adata.obs["total_counts"], ax=axs[0])
    sns.histplot(adata.obs["total_counts"][adata.obs["total_counts"] < 10000], bins=40, ax=axs[1])
    sns.histplot(adata.obs["n_genes_by_counts"], bins=60, ax=axs[2])
    sns.histplot(adata.obs["n_genes_by_counts"][adata.obs["n_genes_by_counts"] < 4000], bins=60, ax=axs[3])
    plt.tight_layout()
    plt.savefig(PLOTS / "01_qc_metrics_distributions.png", dpi=DPI, bbox_inches="tight")
    plt.close()
    every = adata.obs[["in_tissue", "array_row", "array_col", "total_counts", "n_genes_by_counts", "pct_counts_MT"]].copy()
    every["pixel_x"], every["pixel_y"] = adata.obsm["spatial"][:, 0], adata.obsm["spatial"][:, 1]

    sc.pp.filter_cells(adata, min_counts=2000)
    sc.pp.filter_genes(adata, min_cells=10)
    # Calculate HVG
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=4000)
    # Normalization and clustering
    sc.pp.normalize_total(adata, inplace=True)
    sc.pp.log1p(adata)
    sc.pp.pca(adata)
    sc.pp.neighbors(adata)
    sc.tl.umap(adata)
    sc.tl.leiden(adata, resolution=0.7)
    sc.pl.umap(adata, color=["total_counts", "n_genes_by_counts", "leiden"], wspace=0.4, show=False)
    plt.savefig(PLOTS / "02_umap_qc_leiden.png", dpi=DPI, bbox_inches="tight")
    sc.pl.umap(adata, color=["TYROBP", "FCER1G", "leiden"], wspace=0.1, show=False)
    plt.savefig(PLOTS / "03_umap_genes_leiden.png", dpi=DPI, bbox_inches="tight")
    sc.set_figure_params(facecolor="white", figsize=(8, 8))
    sc.pl.spatial(adata, color="leiden", show=False)
    plt.savefig(PLOTS / "04_spatial_leiden_clusters.png", dpi=DPI, bbox_inches="tight")
    # Clustering annotation (every cluster; A1's code listed 0 to 10)
    annotation = {str(k): f"Cluster_{k}" for k in adata.obs["leiden"].cat.categories}
    adata.obs["cluster"] = pd.Categorical(adata.obs.leiden.replace(annotation))
    sc.pl.spatial(adata, color="cluster", show=False)
    plt.savefig(PLOTS / "05_spatial_annotated_clusters.png", dpi=DPI, bbox_inches="tight")
    plt.close("all")
    every["passes_filter"] = every.index.isin(adata.obs_names).astype(int)
    every["cluster"] = adata.obs["cluster"].astype(str).reindex(every.index).fillna("")
    every.index.name = "barcode"
    every.to_csv(SPOTS / "spots.csv")
    adata.write_h5ad(SPOTS / "spots_clustered.h5ad", compression="gzip")
    print(adata.shape, adata.obs["cluster"].value_counts().to_dict(), list(adata.obs["cluster"].cat.categories), list(adata.uns["cluster_colors"]), f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
