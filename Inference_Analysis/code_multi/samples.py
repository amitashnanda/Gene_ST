"""The Visium samples of the multi-sample crypt analysis. One folder per sample
beside small_intestine_A1, with the folders data, spots, results, summary and logs. small_intestine_A1 has its own code; `a1_check` runs this code on A1 as a comparison.

Per sample: the library id inside the count file; the folder that counts and spatial/ are copied from; the slide (the frame of
tissue_positions_list.csv; read in place); µm per slide pixel (the patch tool's source pixel size); the patch sets (folder name ->
inference key, patch folder, folder of the <patch>_coordinates.json files); for crypt_position.py the genes of the crypt axis and the region map of the slide (label image,
slide pixels per label pixel, classes on the deep side, classes on the lumen side); whether it is annotated (the annotation is the inference set's).
SI D1 is left out: no Visium counts or spatial folder were found."""
import os
from pathlib import Path

IA = Path(__file__).resolve().parents[1]                                   # Gene_ST/Inference_Analysis
ROOT = IA.parent                                                           # Gene_ST
OLD = Path("/path/to/Gene_ST/dataset/visium")      # Space Ranger output, one folder per section: filtered_feature_bc_matrix.h5 and spatial/
INF = ROOT / "dataset" / "inference_dataset"                               # read only
SI_REG = ROOT / "results/fm/v3/analysis/visium_si_regions_20261123"        # 0 glass, 1 villi, 2 crypt zone, 3 lymphoid, 4 muscle, 5 loose tissue; 1 px = 8 slide px
LI_REG = ROOT / "results/benchmark/v3/genest_page"                         # li_<A1|A2>_regions.npy: 0 glass, 1 mucosa, 2 lymphoid, 3 other tissue (2,000 px preview)
SCRATCH = Path(os.environ.get("SCRATCH", "/tmp")) / "tmp" / "inference_analysis"          # only for a1_check

SI_GENES = dict(base=["OLFM4", "DEFA5", "DEFA6", "PLA2G2A", "REG3A", "LYZ", "MKI67", "SOX9", "ITLN2", "PRSS2"],
                top=["FABP2", "APOA1", "APOA4", "APOB", "APOC3", "ALPI", "RBP2", "SLC15A1", "ENPEP", "KRT20"],
                base_name="base genes (stem and Paneth cells)", top_name="villus genes (enterocytes)", top_word="villus")
LI_GENES = dict(base=["LGR5", "SMOC2", "ASCL2", "OLFM4", "MKI67", "TOP2A", "LEFTY1", "REG4"],
                top=["CA1", "CA4", "AQP8", "CEACAM7", "GUCA2B", "MS4A12", "SLC26A2", "KRT20"],
                base_name="base genes (stem and dividing cells)", top_name="surface genes (mature colonocytes)", top_word="surface")
# marker sets for naming the clusters (cluster_markers.py): mean z score per cluster
SI_ZONES = {"crypt base": ["OLFM4", "LGR5", "DEFA5", "DEFA6", "PLA2G2A", "REG3A", "LYZ"], "villus": ["FABP2", "APOA1", "APOB", "ALPI", "RBP2", "SLC15A1"],
            "villus tip": ["APOA4", "APOC3", "ADA", "NT5E"], "lymphoid": ["CD79A", "MS4A1", "CD19", "CD3E", "CCL19", "CCL21", "CR2"],
            "muscle": ["DES", "ACTG2", "MYH11", "CNN1", "ACTA2"], "submucosa / stroma": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA"]}
LI_ZONES = {"crypt base": ["LGR5", "SMOC2", "ASCL2", "OLFM4", "MKI67", "TOP2A", "REG4"], "crypt top / surface": ["CA1", "CA4", "AQP8", "CEACAM7", "GUCA2B", "MS4A12", "SLC26A2"],
            "goblet cells": ["MUC2", "TFF3", "CLCA1", "FCGBP", "SPINK4", "ZG16"], "lymphoid": ["CD79A", "MS4A1", "CD19", "CD3E", "CCL19", "CCL21", "CR2"],
            "muscle": ["DES", "ACTG2", "MYH11", "CNN1", "ACTA2"], "submucosa / stroma": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA"]}


def _si(s, n_patches):
    return dict(title=f"small intestine {s}", tissue="si", library=f"V19T26-028_{s}", old=OLD / f"PMID_34845373_SI_{s[0]}", slide=INF / f"small_intestine/{s}.jpg",
                slide_wh=(47616, 48128), um=0.1725, n_patches=n_patches,
                sets={"final_patches_1": dict(key=f"small_intestine_final_patches_1_{s}", dir=INF / f"small_intestine/final_patches_1/{s}", coords=INF / f"small_intestine/final_patches_1/{s}")},
                genes=SI_GENES, zones=SI_ZONES, regions=dict(file=SI_REG / f"regions_{s}.png", k=8.0, deep=(3, 4, 5), lumen=(0, 1)), annotated=False,
                final_model=("fm", "hibou_l_frozen_raw_rgb", "averaged"))


def _li(s, wh, um, k, n_patches):
    d = INF / f"large_intestine/LI_{s}_final_patches_new"
    return dict(title=f"large intestine {s}", tissue="li", library=s, old=OLD / f"GSE158328_Adult_{s}", slide=INF / f"large_intestine/{s}_LI.jpg", slide_wh=wh, um=um,
                n_patches=n_patches, sets={"final_patches_new": dict(key=f"large_intestine_final_patches_new_{s}", dir=d / "Images", coords=d / "metadata")},
                genes=LI_GENES, zones=LI_ZONES, regions=dict(file=LI_REG / f"li_{s}_regions.npy", k=k, deep=(2, 3), lumen=(0,)), annotated=True,
                final_model=("fm", "hibou_l_frozen_raw_rgb", "averaged"))


SAMPLES = {
    "small_intestine_B1": _si("B1", 12),
    "small_intestine_C1": _si("C1", 9),
    "large_intestine_A1": _li("A1", (7042, 6710), 1.193, 7042 / 2000, 14),
    "large_intestine_A2": _li("A2", (6997, 7084), 1.2, 7084 / 2000, 15),
}
# The final model's analysis of the old colon patches (1:1 crops of the slide, positions in patch_coords.txt), beside final_patches_new in each
# averaged/best/last folder of large_intestine_<A1|A2>/results/fm/hibou_l_frozen_raw_rgb. Own entries, so that the section's annotated set and its summary/ stay as
# they are: no annotation on these patches; summaries in summary/old_patches.
for _s in ("A1", "A2"):
    _n = f"large_intestine_{_s}"
    SAMPLES[f"{_n}_old_patches"] = dict(SAMPLES[_n], title=f"large intestine {_s}, old patches", annotated=False, here=IA / _n, summary=IA / _n / "summary" / "old_patches",
                                        sets={"old_patches": dict(key=f"large_intestine_old_patches_{_s}", dir=INF / f"large_intestine/old_patches_{_s}")})
# The same for the old small-intestine patches of B1 and C1 (A1's old patches are in small_intestine_A1, analysed with its own code)
for _s in ("B1", "C1"):
    _n = f"small_intestine_{_s}"
    SAMPLES[f"{_n}_old_patches"] = dict(SAMPLES[_n], title=f"small intestine {_s}, old patches", annotated=False, here=IA / _n, summary=IA / _n / "summary" / "old_patches",
                                        sets={"old_patches": dict(key=f"small_intestine_old_patches_{_s}", dir=INF / f"small_intestine/old_patches/old_patches_{_s}")})
# the check: this code on A1's final_patches_1 (A1's data read in place), written to a scratch folder
SAMPLES["a1_check"] = dict(_si("A1", 17), title="small intestine A1 (check of the code)", here=SCRATCH / "a1_check", data=IA / "small_intestine_A1/data", annotated=True)
