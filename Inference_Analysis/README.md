# Inference analysis: from predicted crypts to gene expression

This folder turns the predictions of a model on a Visium section into data per crypt: which spots belong to each crypt, their barcodes, and their expression. It runs on the CPU. No model is run here; the predictions are read from `results/`.

```text
Inference_Analysis/
├── code_multi/               # The analysis for any section; samples.py describes the sections
├── small_intestine_A1/code/  # The first version, made for small intestine A1
└── scripts/                  # Launchers
```

Each section gets its own folder here with `data/`, `spots/`, `results/`, `summary/` and `logs/`. These folders hold data and results and are not in the repository.

## Run

```bash
bash Inference_Analysis/scripts/run_sample.sh small_intestine_B1            # all steps for one section
bash Inference_Analysis/scripts/run_old_patches.sh                          # the GeneST model on a second patch set of a section
bash Inference_Analysis/scripts/run_small_intestine_A1.sh                   # the first version, section A1
```

A run that was stopped can be started again. Finished results are skipped.

**Before the first run**
- The predictions of the models have to be in `results/`: `src/models/fm/infer_patches.py` or `src/benchmark/visium/visium_inference.py`.
- The Space Ranger output of every section lies in `dataset/visium/<section>/`: `filtered_feature_bc_matrix.h5`, the folder `spatial/` and the slide image. `copy_data.py` copies what it needs. For section A1 of the small intestine, put these files into `Inference_Analysis/small_intestine_A1/data/`.
- Step 6 needs a map of the tissue regions of the section, a label image that says where the deep tissue and the lumen are. Its place is given in `code_multi/samples.py`.

## Steps

| Step | Script | What it does | Environment |
|---|---|---|---|
| 0 | `copy_data.py` | brings the Space Ranger counts and the `spatial/` folder of the section into `data/` and checks them | `spatial` |
| 1 | `preprocess_spots.py` | filters the spots and clusters them | `sc_model` |
| 2 | `prepare_crypts.py` | maps the predicted outlines to slide pixels; marks duplicates and crypts cut by a patch border | `spatial` |
| 3 | `extract_crypts.py` | writes barcodes, an expression file and pictures for every crypt | `sc_model` |
| 4 | `summarize.py` | tables over all results | `spatial` |
| 5 | `check_outputs.py` | checks outlines, spots, files and patch positions | both |
| 6 | `crypt_position.py` | places the spots at the bottom, middle or top of the crypt, by geometry and by genes | `sc_model` |
| 7 | `cluster_markers.py` | marker genes of the clusters | `sc_model` |

`verify_overlay.py` draws one stored outline on its patch. `write_readme.py` writes a summary page for a section.

**Rule for a spot:** a spot belongs to a crypt when its circle touches the outline of the crypt. The circle has the diameter that Space Ranger gives for the full-resolution image, 65 µm. A spot can belong to two neighbouring crypts.

## Output for one crypt

`<section>/results/<category>/<model>/<weights>/<patch set>/extracted_regions/crypts/`

| File | Content |
|---|---|
| `<patch>_crypt_<id>_spot_barcodes.csv` | barcodes, clusters and positions of the spots |
| `<patch>_crypt_<id>_adata.h5ad` | expression of the spots |
| `<patch>_crypt_<id>_mask_coords.json` | outline in slide pixels |
| `<patch>_crypt_<id>_extracted.png`, `_scanpy.png` | pictures of the crypt with its spots |

## Crypt axis

The scripts in `spatial_mapping/` read these files and place every spot on the centre line of its crypt. They write the mean expression of the top, the middle and the bottom of each crypt, as expression and survival files for Hegemon.

| Script | How it finds the top of a crypt |
|---|---|
| `spatial_mapping.py` | by the expression of base and surface genes |
| `spatial_mapping_corrected.py` | by the depth in the tissue; every crypt counts once |
| `spatial_mapping_corrected_LI.py` | the same for the large intestine, by the distance to the mucosal surface |

## A new section

1. Run the model on the patches of the section (`src/models/fm/infer_patches.py`) and list the patch set in `src/benchmark/configs/patch_sets.yaml`.
2. Add the section to `code_multi/samples.py`: slide image, pixel size, patch folder, Visium data, and the genes of the crypt axis.
3. Run `scripts/run_sample.sh <name>`.
