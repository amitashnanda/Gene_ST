#!/usr/bin/env python
"""Step 7: what the Leiden clusters of the slide are, from their genes. CPU, env sc_model.
Cluster numbers are each slide's own, so every slide needs a reading of its marker genes. This step writes what it needs:
- per cluster its top marker genes (scanpy rank_genes_groups, Wilcoxon, on the normalized log counts of step 1);
- the mean z score of known marker sets of the tissue's zones (samples.py: small intestine: crypt base, villus, villus tip, lymphoid, muscle, submucosa / stroma; large
  intestine: crypt base, crypt top / surface, goblet cells, lymphoid, muscle, submucosa / stroma);
- a suggested zone = the set with the highest score when it is at least 0.5 and 0.2 above the next one, else "mixed"; a suggestion to be checked, not a cell-type call.

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/sc_model/bin/python code_multi/cluster_markers.py
-> summary/cluster_markers.csv, summary/cluster_markers.md, spots/plots_output/06_zone_scores.png"""
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scanpy as sc  # noqa: E402

from common import CFG, SPOTS, SUMMARY, TITLE  # noqa: E402

warnings.filterwarnings("ignore")


def main():
    SUMMARY.mkdir(exist_ok=True)
    A = sc.read_h5ad(SPOTS / "spots_clustered.h5ad")                      # X = log1p of the normalized counts (step 1)
    order = sorted(A.obs["cluster"].cat.categories, key=lambda c: int(c.split("_")[1]))
    sc.tl.rank_genes_groups(A, "cluster", method="wilcoxon", n_genes=50)
    R = A.uns["rank_genes_groups"]
    top = {c: [g for g in R["names"][c][:10]] for c in order}
    zones = {z: [g for g in gs if g in A.var_names] for z, gs in CFG["zones"].items()}
    genes = sorted({g for gs in zones.values() for g in gs})
    X = A[:, genes].to_df()
    Z = (X - X.mean()) / X.std().replace(0, np.nan)
    per_spot = pd.DataFrame({z: Z[gs].mean(1) for z, gs in zones.items() if gs})
    per_cluster = per_spot.groupby(A.obs["cluster"].astype(str).values).mean().loc[order]
    rows = []
    for c in order:
        s = per_cluster.loc[c].sort_values(ascending=False)
        sug = s.index[0] if s.iloc[0] >= 0.5 and s.iloc[0] - s.iloc[1] >= 0.2 else f"mixed ({s.index[0]} / {s.index[1]})"
        rows.append(dict(cluster=c, spots=int((A.obs["cluster"] == c).sum()), suggested_zone=sug, top_genes=", ".join(top[c]), **{f"score_{z}": round(float(per_cluster.loc[c, z]), 2) for z in per_cluster.columns}))
    D = pd.DataFrame(rows)
    D.to_csv(SUMMARY / "cluster_markers.csv", index=False)
    L = [f"# Clusters of {TITLE}: marker genes and zone scores ({time.strftime('%Y-%m-%d %H:%M')})", "",
         f"Leiden clusters of step 1 ({A.n_obs:,} spots). Zone score = mean z score (over the slide's spots) of a known marker set, averaged over the cluster's spots. "
         "Suggested zone: the highest score when it is at least 0.5 and 0.2 above the next; **a suggestion from the genes to be checked, not a cell-type call.** "
         "Top genes: Wilcoxon test of the cluster against all others.", "",
         "| Cluster | Spots | Suggested zone | " + " | ".join(per_cluster.columns) + " | Top genes |", "|---|---|---|" + "---|" * len(per_cluster.columns) + "---|"]
    for r in rows:
        L.append(f"| {r['cluster']} | {r['spots']} | {r['suggested_zone']} | " + " | ".join(f"{r[f'score_{z}']:+.2f}" for z in per_cluster.columns) + f" | {r['top_genes']} |")
    L += ["", "Marker sets: " + "; ".join(f"**{z}**: {', '.join(gs)}" for z, gs in zones.items()) + "."]
    missing = [g for gs in CFG["zones"].values() for g in gs if g not in A.var_names]
    if missing:
        L.append(f"Not measured on this slide (in fewer than 10 spots): {', '.join(sorted(set(missing)))}.")
    (SUMMARY / "cluster_markers.md").write_text("\n".join(L) + "\n")
    fig, ax = plt.subplots(figsize=(1.2 * len(per_cluster.columns) + 3, 0.45 * len(order) + 1.5))
    im = ax.imshow(per_cluster.to_numpy(), cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_xticks(range(len(per_cluster.columns)), per_cluster.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(order)), order)
    for i in range(len(order)):
        for j in range(len(per_cluster.columns)):
            ax.text(j, i, f"{per_cluster.iloc[i, j]:+.1f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, ax=ax, label="mean z score")
    ax.set_title(f"{TITLE}: zone scores per cluster")
    plt.tight_layout()
    plt.savefig(SPOTS / "plots_output" / "06_zone_scores.png", dpi=150)
    print("\n".join(L[4:]))


if __name__ == "__main__":
    main()
