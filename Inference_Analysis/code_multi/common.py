"""Paths, patch sets and small helpers of the crypt analysis of one Visium sample; the sample is named by the environment variable IA_SAMPLE (samples.py).
The same functions as small_intestine_A1/code/common.py, with the sample's values instead of A1's. Used by every step; no scanpy import here
(env `spatial`: copy_data, prepare_crypts, summarize, check_outputs --masks/--positions; env `sc_model`: preprocess_spots,
extract_crypts, check_outputs --files, crypt_position, cluster_markers)."""
import json
import os
from pathlib import Path

from samples import IA, ROOT, SAMPLES  # noqa: F401

NAME = os.environ.get("IA_SAMPLE", "")
if NAME not in SAMPLES:
    raise SystemExit(f"set IA_SAMPLE to one of {sorted(SAMPLES)} (got {NAME!r})")
CFG = SAMPLES[NAME]
HERE = Path(CFG.get("here", IA / NAME))                                    # Inference_Analysis/<sample>
DATA = Path(CFG.get("data", HERE / "data"))
SPOTS, RESULTS = HERE / "spots", HERE / "results"
SUMMARY = Path(CFG.get("summary", HERE / "summary"))                        # own summary folder of a sample entry
TITLE = CFG["title"]
SAMPLE = CFG["library"]
SLIDE = Path(CFG["slide"])
SLIDE_NAME = SLIDE.name
SLIDE_W, SLIDE_H = CFG["slide_wh"]
UM_PER_PX = CFG["um"]                                                      # of the slide
WEIGHTS = ("averaged", "best", "last")
SETS = CFG["sets"]                                                         # short name (folder here) -> inference key, patch folder, coordinate folder
SHORT = {v["key"]: k for k, v in SETS.items()}
ANNOTATED = CFG["annotated"]
ANNOTATION = ("annotation", "user_annotation", "Manual annotation")      # shown next to the models: category, model folder, title


def patch_infos(short):
    """{patch file: patch_info} of one patch set: where the patch lies on the slide (slide pixels).
    patch_coords.txt (old patches, full resolution) or <stem>_coordinates.json of the patch tool (crop at full resolution, exported at the set's pixel size),
    found in the set's coordinate folder (the patch folder itself for SI; metadata/ next to Images/ for LI)."""
    d, out = SETS[short]["dir"], {}
    t = d / "patch_coords.txt"
    if t.is_file():
        for ln in t.read_text().splitlines()[1:]:
            f = ln.split()
            if f:
                x0, y0, x1, y1, w, h = (int(v) for v in f[1:7])
                out[f[0]] = dict(wsi_xmin=x0, wsi_ymin=y0, wsi_xmax=x1, wsi_ymax=y1, original_width=w, original_height=h, output_width=w, output_height=h, coordinates_file=t.name)
        return out
    cdir = Path(SETS[short].get("coords", d))
    for p in sorted(d.glob("*.png")):
        c = cdir / (p.stem + "_coordinates.json")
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
    """One crypt's <patch>_crypt_<id>_adata.h5ad. The files hold the tissue image in low resolution only (it is the same in all of them); images=True puts the two
    images (key hires and lowres) back from spots/spots_clustered.h5ad, so that scanpy draws the tissue sharply."""
    import anndata
    a = anndata.read_h5ad(h5ad)
    if images:
        b = anndata.read_h5ad(SPOTS / "spots_clustered.h5ad", backed="r")
        a.uns["spatial"][SAMPLE]["images"] = {k: v[()] if hasattr(v, "shape") and not isinstance(v, dict) else v for k, v in b.uns["spatial"][SAMPLE]["images"].items()}
        b.file.close()
    return a
