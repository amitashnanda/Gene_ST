# GeneST

GeneST is a deep learning and transformer based image-processing and segmentation workflow for spatial transcriptomics. It outlines the crypts of the human intestine in histology images and gives every crypt the gene expression measured at its place in the tissue. This makes it possible to study spatially distributed genes crypt by crypt. The workflow is built for high-performance computing.

## The GeneST Framework

```text
labelled images ──> preprocessing ──> training and benchmark ──> GeneST model
                                                                      │
Visium H&E image ──> patches ───────────────────────────────> prediction ──> crypts on the slide ──> spots and expression ──> crypt axis
```

1. **Preprocessing.** Images from several sources are brought to one pixel size and divided into training and validation images by patient or slide. Colour-normalized copies are made for comparison.
2. **Segmentation.** A pathology foundation model reads the whole image at two scales. A trained adapter and a Mask2Former head outline every crypt.
3. **Benchmark.** Other models are trained on the same images and scored in the same way.
4. **Application to Visium.** The trained model outlines the crypts in the H&E image of a 10x Genomics Visium section, without retraining.
5. **Expression per crypt.** Every crypt gets the barcodes and the expression of the spots that touch it.
6. **Crypt axis.** The spots are placed along each crypt, from its bottom to its top.

The models know two classes:

| Class | Shape | Meaning |
|---|---|---|
| `Crypt` | U-shaped | a crypt cut lengthwise |
| `Gland` | O-shaped | a crypt cut across |

## Repository Layout

```text
Gene_ST/
├── env/                      # Conda environments as YAML files
├── src/
│   ├── configs/              # Settings of the data: sources, pixel sizes, split, colour
│   ├── scripts/              # set_paths.sh: sets the folders after cloning
│   ├── genest/               # Shared library: scale, colour, split, scoring, training loop
│   ├── preprocessing/        # Training data, data checks, Visium patches
│   ├── models/
│   │   ├── fm/               # Pathology foundation models: the GeneST model
│   │   ├── yolo/             # YOLO26-seg
│   │   ├── maskrcnn/         # Mask R-CNN
│   │   ├── mask2former/      # Mask2Former Swin-T
│   │   ├── unet/             # U-Net
│   │   ├── dino_yolo_sam/    # DINOv3 distillation, YOLO26-seg and SAM
│   │   └── ensemble/         # Ensembles, test-time augmentation, robustness
│   ├── benchmark/            # Benchmark table; inference of all models on Visium patches
│   └── slide_explorer/       # Viewer and patch selector for very large slides
├── Inference_Analysis/       # Spots, barcodes and expression of every predicted crypt
├── spatial_mapping/          # Position of the spots along the crypt axis
├── Figures/                  # Figures of the project
├── Gene_ST_v0/               # First version of the project (DINOv3, YOLO11, SAM)
├── README.md
└── .gitignore
```

Inside a folder, settings are in `configs/`, launchers in `scripts/` and tests in `tests/`. Most folders have their own README.

These folders are created on your machine and are not in the repository:

```text
├── dataset/                  # Images, annotations, Visium data
├── models/                   # Pretrained weights
├── runs/                     # Training runs: status, logs, weights, scores
└── results/                  # Predictions on new images, tables
```

## **Features**
* **Slide Explorer:** An interactive tool to open very large slides (.czi, .svs, .tif, .png, .jpg), select patches or regions of interest, and export them with their slide coordinates.
* **Preprocessing:** One pixel size for all images, whole images without cropping, a split by patient or slide, and colour normalization that leaves glass alone.
* **Pathology Foundation Models:** Hibou-L, UNI and UNI2-h as frozen encoders at two scales, with an adapter and a Mask2Former head. LoRA and fine-tuning of the encoder are included.
* **Model Benchmark:** YOLO26, Mask R-CNN, Mask2Former and U-Net, trained and scored under one protocol, and ensembles of several models.
* **DINOv3 Distillation and SAM:** Distillation of DINOv3 into the YOLO26 backbone on unlabelled images, and refinement of the masks with SAM.
* **Evaluation:** Average precision per class, tissue and stain, with bootstrap confidence intervals and paired comparisons of models.
* **Visium Inference:** Prediction on section patches, exact mapping to slide pixels, and removal of duplicates from overlapping patches.
* **Crypt-Level Expression:** Barcodes, expression file and pictures for every predicted crypt, and its position from bottom to top.

## Datasets

**Labelled images** for training and validation. For this project, every crypt was outlined as a polygon and labelled as U-shaped or O-shaped. These annotations are not part of the repository.

| Source | Tissue | Stain | Folder in `dataset/dataset_raw/` | Access |
|---|---|---|---|---|
| In-house collections (three groups) | normal colon | IHC | `raw_unique_final_method2`, `Normal-Colon-In-House`, `Normal-Colon-In-House-BooleanLab` | not public |
| UniToPatho | normal colon mucosa | H&E | `unitopath-public` | [IEEE DataPort](https://doi.org/10.21227/9fsv-tm25), CC BY 4.0 |
| GTEx, two sets | terminal ileum | H&E | `GTEX`, `GTEX-2` | [NCI Imaging Data Commons](https://doi.org/10.5281/zenodo.11099100), CC BY 4.0 |
| Tissue-microarray cores (Dataverse) | normal colorectal mucosa | H&E and IHC | `Dataverse` | [DataverseNO](https://doi.org/10.18710/DIGQGQ), CC0 1.0 |

**Visium sections** for inference only. They are not used for training, for the colour targets or for the score thresholds.

| Section | Tissue | Folder in `dataset/visium/` | Access |
|---|---|---|---|
| A1, B1, C1, D1 | ileum | `PMID_34845373_SI_A`, `_SI_B`, `_SI_C` (D1: image only) | [Mendeley Data](https://doi.org/10.17632/v8s9nz948s.1), CC BY 4.0 |
| A1, A2 | colon | `GSE158328_Adult_A1`, `_A2` | [GEO, GSE158328](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE158328) |

**Folders that the code expects**

```text
dataset/
├── dataset_raw/<source>/
│   ├── Images/                       # the images
│   ├── _annotations.coco.json        # outlines in COCO format: 1 = Crypt, 2 = Gland
│   └── mapping.csv                   # file_name, bytes, sha256 of every image
├── inference_dataset/                # Visium slide images and their patches
├── visium/<section>/                 # Space Ranger output: filtered_feature_bc_matrix.h5 and spatial/
├── references/ihc_reference.png      # reference image of the IHC colour target
└── derived/v3/                       # written by the preprocessing ("v3" is the version of the data protocol)
```

Sources, pixel sizes and split settings are in [`src/configs/config_v3.yaml`](src/configs/config_v3.yaml).
- **Public sources only:** delete the in-house folders from the list `sets` in this file.
- **Your own images:** add the source and its pixel size there, and a rule for its patients or slides in `src/genest/split.py`.

## Models

| Model | Folder | Starts from | What it reads |
|---|---|---|---|
| **GeneST model:** frozen Hibou-L, adapter, Mask2Former head | `src/models/fm` | [Hibou-L](https://huggingface.co/histai/hibou-L); head from [Mask2Former, COCO](https://huggingface.co/facebook/mask2former-swin-large-coco-instance) | raw RGB, tiles of 448 px at 0.5 and 1.0 µm per pixel |
| UNI or UNI2-h as the encoder | `src/models/fm` | [UNI](https://huggingface.co/MahmoodLab/UNI), [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) (access on request) | the same |
| Hibou-L with LoRA or fine-tuned | `src/models/fm` | a finished GeneST model | the same |
| YOLO26m-seg | `src/models/yolo` | COCO weights | long side of 1,024 px |
| Mask R-CNN, ResNet-50-FPN v2 | `src/models/maskrcnn` | COCO weights | whole image at 1.0 µm per pixel |
| Mask2Former, Swin-T | `src/models/mask2former` | [COCO weights](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance) | whole image at 1.0 µm per pixel |
| U-Net, ResNet-50 | `src/models/unet` | ImageNet weights | whole image at 1.0 µm per pixel |
| DINOv3 distillation, YOLO26m-seg, SAM | `src/models/dino_yolo_sam` | DINOv3 ViT-B/16, COCO weights | canvas of 1,024 px |
| Ensembles | `src/models/ensemble` | stored predictions of the models above | outlines and scores |

**The GeneST model.** The encoder is frozen; only the adapter and the head are trained. Tiles at 0.5 µm per pixel show the outline of a crypt, and tiles at 1.0 µm per pixel show the tissue around it. The adapter joins the features of both scales. The head predicts a mask, a class and a score for every crypt. After training, the weights saved between epoch 20 and the last epoch are averaged into one file, which makes the predictions.

## Setup

1. **Clone the repository.**
   ```bash
   git clone https://github.com/amitashnanda/Gene_ST.git
   cd Gene_ST
   ```

2. **Create the environments** from the YAML files in `env/` (Linux, 64 bit). Details: [`env/README.md`](env/README.md).
   ```bash
   PIP_NO_DEPS=1 conda env create -f env/spatial.yaml           # preprocessing, all models except YOLO, tables, slide explorer
   PIP_NO_DEPS=1 conda env create -f env/bench_yolo26.yaml      # YOLO26 and SAM
   PIP_NO_DEPS=1 conda env create -f env/sc_model.yaml          # expression analysis
   ```

3. **Set your folders.** The settings hold placeholders such as `/path/to/Gene_ST`. This script fills them in.
   ```bash
   bash src/scripts/set_paths.sh <folder of the conda environments> <cache folder>
   ```

4. **Prepare the shell.** All commands below start in the main folder.
   ```bash
   PY=<folder of the conda environments>/spatial/bin/python
   YPY=<folder of the conda environments>/bench_yolo26/bin/python
   export PYTHONPATH=src:src/models PYTHONNOUSERSITE=1
   ```

5. **Get the pretrained weights.** UNI and UNI2-h need a request for access and a Hugging Face login. Every model has its own licence.
   ```bash
   $PY src/models/fm/download_weights.py
   ```
   The YOLO weights are described in [`env/README.md`](env/README.md).

**Hardware.** Training was done on NVIDIA A100 GPUs. Preprocessing, scoring and the expression analysis run on the CPU.

| Training run | GPUs | Memory per GPU | Minutes per epoch |
|---|---|---|---|
| GeneST model (frozen Hibou-L, two scales) | 4 | 20 to 26 GB | 3.9 |
| the same with UNI2-h | 4 | 21 to 23 GB | 5.2 |
| Mask2Former Swin-T | 4 | 20 GB | 2.2 |
| Mask R-CNN | 4 | 9 GB | 1.1 |
| U-Net | 4 | 7 GB | 1.0 |
| YOLO26m-seg | 1 | about 30 GB | 0.75 |

## Main Scripts

### 1. Preprocessing

```bash
$PY src/preprocessing/training_data/build_manifest.py        # list of all images: patient or slide, stain, pixel size
$PY src/preprocessing/training_data/make_split.py            # training and validation images
$PY src/preprocessing/training_data/resample_images.py       # every image at 0.5 µm per pixel
$PY src/preprocessing/training_data/build_yolo_native.py     # original pixels, for YOLO
$PY src/preprocessing/training_data/normalize_reinhard.py    # colour-normalized image sets
$PY src/preprocessing/training_data/build_stain_sets.py      # image sets normalized per stain
$PY src/preprocessing/checks/check_dataset.py                # checks of all image sets
```

More: [`src/preprocessing/README.md`](src/preprocessing/README.md)

### 2. Training

```bash
# GeneST model on four GPUs
$PY src/models/fm/train.py --encoder hibou_l --tile 448 --um-coarse 1.0 --head mask2former \
    --epochs 100 --patience 30 --devices 0,1,2,3 --tag s0 --seed 0

# the same with another encoder: --encoder uni  or  --encoder uni2_h

# YOLO26m-seg on GPU 0: P00 raw RGB, P01 and P02 colour-normalized, P04 stain augmentation
bash src/models/yolo/scripts/run.sh P00 0 --tag s0 --seed 0

# Mask R-CNN, Mask2Former and U-Net on four GPUs; --variant reinhard_ihc for colour-normalized images
bash src/models/maskrcnn/scripts/run.sh 0,1,2,3 --variant raw --tag s0 --seed 0
bash src/models/mask2former/scripts/run.sh 0,1,2,3 --variant raw --tag s0 --seed 0
bash src/models/unet/scripts/run.sh 0,1,2,3 --variant raw --tag s0 --seed 0

# DINOv3 distillation, YOLO26m-seg and SAM: the whole pipeline
TAG=run1 bash src/models/dino_yolo_sam/scripts/pipeline.sh
```

Every run gets its own folder in `runs/<model>/v3/` with its settings, logs, weights and scores. Every `run.sh` starts the training in the background and prints this folder. When training ends, the weights are scored on the validation images. The weights of the saved epochs are also averaged into one file; for YOLO this is a separate command, see its README.

More: the README of each model, for example [`src/models/fm/README.md`](src/models/fm/README.md) for LoRA, fine-tuning and the scale probes.

### 3. Benchmark

```bash
# scores of one run on the validation images
$PY src/models/fm/evaluate.py --run runs/fm/v3/hibou_l/<run> --checkpoints --device 0
$YPY -m yolo.evaluate --run runs/yolo/v3/<run> --checkpoints --devices 0
$PY -m maskrcnn.evaluate --run runs/maskrcnn/v3/<run> --checkpoints --devices 0,1,2,3      # also mask2former, unet

# two models on the same images, with a paired bootstrap
$PY src/models/fm/compare.py --ref "A=<run>:<weights>" --arm "B=<run>:<weights>" --name <name>

# table of all models; the runs are listed in src/benchmark/configs/benchmark_v3.yaml
$PY src/benchmark/tables/table.py --compare

# ensembles of stored predictions; members in src/models/ensemble/configs/members.yaml
$PY src/models/ensemble/score_validation.py
```

The main measure is the mask average precision of U-shaped crypts on H&E images. More: [`src/genest/README.md`](src/genest/README.md), [`src/benchmark/README.md`](src/benchmark/README.md)

### 4. Inference on new images

```bash
# select patches and export them with their coordinates (src/slide_explorer/README.md)
$PY src/slide_explorer/slide_explorer.py <slide or folder>

# outline the crypts
$PY src/models/fm/infer_patches.py --run runs/fm/v3/hibou_l/<run> --weights avg_epoch020-070 \
    --input dataset/inference_dataset/<patch folder> --um-per-px <pixel size> --slide <slide image> \
    --name <model>/averaged/<patch set> --device 0
```

`--um-per-px` is the pixel size of the patches in µm. It is not needed for patches from the Slide Explorer, which carry it in their JSON file. The result folder in `results/fm/v3/` holds the outlines (`predictions.json`), a table with slide coordinates (`detections.csv`), the same without duplicates from overlapping patches, and overlays.

### 5. Crypts, spots and expression

```bash
bash Inference_Analysis/scripts/run_sample.sh small_intestine_B1          # sections: Inference_Analysis/code_multi/samples.py
```

This filters and clusters the spots, maps the outlines to the slide, and writes the barcodes, an expression file (`.h5ad`) and pictures for every crypt. More: [`Inference_Analysis/README.md`](Inference_Analysis/README.md)

### 6. Crypt axis

```bash
ln -s ../Inference_Analysis/small_intestine_B1/spots/spots_clustered.h5ad spatial_mapping/PMID_Small_B1.h5ad      # the spots of each section
<folder of the conda environments>/sc_model/bin/python spatial_mapping/spatial_mapping.py --only small_intestine_B1
```

This divides every crypt into top, middle and bottom along its centre line, and writes the mean expression of each part. The names that the script expects for the spots of each section are listed in its settings (`SECTIONS`).

## **Acknowledgments**

1. **University of California San Diego (Boolean Lab)**
2. **Perlmutter Supercomputer**
3. **Lawrence Berkeley National Laboratory**
4. **National Energy Research Scientific Computing Center**

## **Citation**

If you use this work in your research, please cite it as follows:

```bibtex
@software{Nanda_GeneST_2026,
  author = {Nanda, Amitash and Haque, H M Zabir and Sahoo, Debashis},
  title = {{GeneST: Identification of Spatially Distributed Gene with Biologically Interpretable Insights}},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  url = {https://github.com/amitashnanda/Gene_ST}
}
```
