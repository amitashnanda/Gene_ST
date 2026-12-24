# Conda environments

Each YAML file is the exact list of packages of an environment that was used for this project, exported from the working environment.

| File | Used for | Main packages |
|---|---|---|
| `spatial.yaml` | preprocessing, foundation models, Mask R-CNN, Mask2Former, U-Net, ensembles, tables, slide explorer | Python 3.12, torch 2.5.1 (CUDA 12.1), transformers 4.48.1, timm 1.0.12, HistomicsTK 1.4.0, lightly-train 0.12.4 |
| `bench_yolo26.yaml` | YOLO26 training, scoring and inference; SAM refinement | Python 3.12, torch 2.8.0 (CUDA 12.8), Ultralytics 8.4.215 |
| `sc_model.yaml` | `Inference_Analysis/` and `spatial_mapping/` | Python 3.12, scanpy 1.11.5, anndata 0.12.6 |

## Create

```bash
PIP_NO_DEPS=1 conda env create -f env/spatial.yaml
conda activate spatial
python -c "import torch, transformers, timm; print(torch.__version__, torch.cuda.is_available())"
```

- **`PIP_NO_DEPS=1` is needed.** The files list every package with its version. Some of these packages ask for other versions of each other, and pip would stop. With this setting pip installs exactly the list.
- **One version differs** from the original environment: `girder-client` is 5.0.27 instead of 3.2.8, because the older package can no longer be built.
- **Another place:** add `-p <folder>` to the command. The launchers expect the environments in one folder, `<folder>/spatial`, `<folder>/bench_yolo26` and so on. `src/scripts/set_paths.sh` sets that folder.
- **Platform:** Linux, 64 bit, NVIDIA GPU. Data preparation, scoring and most tests also run without a GPU.
- **Size on disk:** `spatial` 11 GB, `sc_model` 12 GB, `bench_yolo26` 7.5 GB.

## Two environments in one run

- `src/models/dino_yolo_sam/distill.py` runs in `spatial` but needs Ultralytics 8.4.215. Link it from the other environment:
  ```bash
  mkdir -p src/models/dino_yolo_sam/vendor
  ln -s <folder>/bench_yolo26/lib/python3.12/site-packages/ultralytics src/models/dino_yolo_sam/vendor/ultralytics
  ```
- The YOLO runs start from COCO weights in `models/yolo/pretrained/`:
  ```bash
  mkdir -p models/yolo/pretrained && cd models/yolo/pretrained
  python -c "from ultralytics.utils.downloads import attempt_download_asset as d; d('yolo26m-seg.pt'); d('yolo26l-seg.pt')"      # environment bench_yolo26
  ```
