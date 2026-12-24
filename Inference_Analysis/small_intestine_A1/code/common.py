"""Paths, patch sets and small helpers of the crypt analysis on the small-intestine Visium slide A1 (sample V19T26-028_A1, PMID 34845373).
Used by every step; no scanpy import here (prepare_crypts and summarize run in env `spatial`, preprocess_spots and extract_crypts in env `sc_model`)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]                     # Inference_Analysis/small_intestine_A1
ROOT = HERE.parents[1]                                         # Gene_ST
DATA, SPOTS, RESULTS, SUMMARY = HERE / "data", HERE / "spots", HERE / "results", HERE / "summary"
INF = ROOT / "dataset" / "inference_dataset" / "small_intestine"
SAMPLE = "V19T26-028_A1"
SLIDE_NAME, SLIDE_W, SLIDE_H = "A1.jpg", 47616, 48128          # = 200323_Smallintestine_V19T26_028-Spot000001.jpg (same file content)
UM_PER_PX = 0.1725                                             # of the slide
WEIGHTS = ("averaged", "best", "last")
# short name (folder here) -> name of the inference folder in results/, where the patches lie, the annotation
SETS = {
    "old_patches": dict(key="small_intestine_old_patches_A1", dir=INF / "old_patches" / "old_patches_A1"),
    "final_patches": dict(key="small_intestine_final_patches_A1", dir=INF / "final_patches" / "A1"),
    "final_patches_1": dict(key="small_intestine_final_patches_1_A1", dir=INF / "final_patches_1" / "A1"),
}
SHORT = {v["key"]: k for k, v in SETS.items()}
ANNOTATION = ("annotation", "user_annotation", "Manual annotation")      # shown next to the models: category, model folder, title


def patch_infos(short):
    """{patch file: patch_info} of one patch set: where the patch lies on the slide (slide pixels).

    old_patches: patch_coords.txt (position and size at full resolution; the patch files are full-resolution crops).
    final_patches, final_patches_1: <stem>_coordinates.json of the patch tool (crop at full resolution, exported at 0.5 µm/px).
    All positions were checked against the slide: the crop, shrunk by area averaging, is the patch pixel by pixel."""
    d, out = SETS[short]["dir"], {}
    t = d / "patch_coords.txt"
    if t.is_file():
        for ln in t.read_text().splitlines()[1:]:
            f = ln.split()
            if f:
                x0, y0, x1, y1, w, h = (int(v) for v in f[1:7])
                out[f[0]] = dict(wsi_xmin=x0, wsi_ymin=y0, wsi_xmax=x1, wsi_ymax=y1, original_width=w, original_height=h, output_width=w, output_height=h, coordinates_file=t.name)
        return out
    for p in sorted(d.glob("*.png")):
        c = d / (p.stem + "_coordinates.json")
        j = json.loads(c.read_text())
        q, e = j["crop_in_source_coordinate_space"], j["export"]
        out[p.name] = dict(wsi_xmin=q["x"], wsi_ymin=q["y"], wsi_xmax=q["x"] + q["width"], wsi_ymax=q["y"] + q["height"], original_width=q["width"], original_height=q["height"],
                           output_width=e["output_width"], output_height=e["output_height"], coordinates_file=c.name)
    return out


def to_slide(xy, info):
    """Pixel positions (centres, x right, y down) in the patch file -> slide pixels. One patch pixel covers original_width / output_width slide pixels."""
    sx, sy = info["original_width"] / info["output_width"], info["original_height"] / info["output_height"]
    return [(info["wsi_xmin"] + (x + 0.5) * sx - 0.5, info["wsi_ymin"] + (y + 0.5) * sy - 0.5) for x, y in xy]


def to_patch(xy, info):
    """Slide pixels -> pixel positions in the patch file (the inverse of to_slide)."""
    sx, sy = info["original_width"] / info["output_width"], info["original_height"] / info["output_height"]
    return [((x - info["wsi_xmin"] + 0.5) / sx - 0.5, (y - info["wsi_ymin"] + 0.5) / sy - 0.5) for x, y in xy]


def result_dir(category, model, weights, short):
    return RESULTS / category / model / weights / short


def load_crypt(h5ad, images=True):
    """One crypt's <patch>_crypt_<id>_adata.h5ad. The files hold the tissue image in low resolution only (it is the same in all of them); images=True puts the two images of the
    old files (key hires and lowres, 1979 x 2000 px) back from spots/spots_clustered.h5ad, so that scanpy draws the tissue sharply."""
    import anndata
    a = anndata.read_h5ad(h5ad)
    if images:
        b = anndata.read_h5ad(SPOTS / "spots_clustered.h5ad", backed="r")
        a.uns["spatial"][SAMPLE]["images"] = {k: v[()] if hasattr(v, "shape") and not isinstance(v, dict) else v for k, v in b.uns["spatial"][SAMPLE]["images"].items()}
        b.file.close()
    return a
