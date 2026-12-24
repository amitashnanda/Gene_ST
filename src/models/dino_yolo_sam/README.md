# DINOv3 distillation, YOLO26 and SAM

This pipeline asks two questions. Does YOLO26m-seg improve when its backbone first learns from DINOv3 on unlabelled images? Do its masks improve when SAM refines them? It is a rebuilt version of the pipeline in `Gene_ST_v0/`.

## Stages

| Stage | Script | What it does | Environment |
|---|---|---|---|
| 0 | `data/make_split.py --write`, `data/build_dataset.py`, `data/check_dataset.py`, `data/build_label_cache.py` | divides the images into a labelled and an unlabelled part, brings them to a canvas of 1,024 px, checks them | `spatial`; the last one `bench_yolo26` |
| 1 | `distill.py` | the YOLO26 backbone learns the features of DINOv3 ViT-B/16 on the unlabelled images | `spatial` |
| 2 | `train.py` | trains YOLO26m-seg from the distilled backbone (`dino`) and from COCO weights (`coco`) | `bench_yolo26` |
| 3 | `evaluate.py --sam`, `infer_patches.py` | scores with and without SAM; prediction of new patches | `bench_yolo26` |
| 4 | `summarize.py` | table of both versions with their paired difference | `bench_yolo26` |

## Before the first run

- **Ultralytics for the distillation:** link the package of `bench_yolo26` into `vendor/`, see [`env/README.md`](../../../env/README.md).
- **DINOv3 weights:** put `dinov3_vitb16_lvd1689m.pth` into `<cache folder>/lightly/models/`. Meta gives access to the weights on request.
- **SAM weights:** put `sam_l.pt` into `models/sam/`.
- **COCO weights of YOLO26:** `models/yolo/pretrained/`, see [`env/README.md`](../../../env/README.md).

## Run

```bash
$PY src/models/dino_yolo_sam/data/make_split.py --write
$PY src/models/dino_yolo_sam/data/build_dataset.py
$PY src/models/dino_yolo_sam/data/check_dataset.py
$YPY src/models/dino_yolo_sam/data/build_label_cache.py

TAG=run1 bash src/models/dino_yolo_sam/scripts/pipeline.sh          # stages 1 to 4
```

The pipeline uses all GPUs of the machine. The same command with the same `TAG` continues a call that was cut off. Its settings are explained at the top of `scripts/pipeline.sh`. Single stages can be started with `scripts/run.sh`.

New patches are prepared with `prepare_patches.py` and predicted with `infer_patches.py`.

## Files

| File | What it does |
|---|---|
| `configs/config.yaml` | all settings |
| `core/canvas.py` | places an image on the canvas without stretching, and maps masks back |
| `core/reinhard_old.py` | colour normalization of the first version |
| `core/sam_refine.py` | SAM sees one crop per crypt; its mask is used only where it agrees with the YOLO mask |
| `tests/` | tests |
