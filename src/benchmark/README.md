# Benchmark

This folder compares finished models. It trains nothing. Environment `spatial`.

## Fair comparison

- All models use the same training and validation images, whole and without cropping.
- All models are scored by `src/genest/evaluation.py` at 0.5 µm per pixel.
- Every row of the table names its images: raw RGB or colour-normalized.
- The models read different pixel sizes: YOLO a long side of 1,024 px, Mask R-CNN, Mask2Former and U-Net 1.0 µm per pixel, the foundation models 0.5 and 1.0 µm per pixel.

| Setting | Mask R-CNN | Mask2Former Swin-T | U-Net |
|---|---|---|---|
| Starts from | COCO | COCO | ImageNet (encoder) |
| Learning rate, new layers and pretrained backbone | 1e-4, 1e-5 | 1e-4, 1e-5 | 3e-4, 3e-5 |
| Weight decay | 0.05 | 0.05 | 1e-4 |
| Warm-up | 2 epochs | 2 epochs | 5 epochs |
| All three | up to 200 epochs, stop after 50 epochs without improvement, validation every 5 epochs, 4 images per step, AdamW | | |

## Table of all models

```bash
$PY src/benchmark/tables/table.py                                  # results/benchmark/v3/benchmark_table.md
$PY src/benchmark/tables/table.py --compare                        # with paired comparisons
$PY src/benchmark/tables/table.py --compare --files averaged       # the averaged weights
```

The runs of the table are listed in `configs/benchmark_v3.yaml`.

## Inference on Visium patches

```bash
$PY src/benchmark/visium/visium_inference.py --list                # every model on every patch set: state
$PY src/benchmark/visium/visium_inference.py --run --gpu 0         # what is missing
$PY src/benchmark/visium/visium_inference.py --overlays            # pictures
```

| File | What it does |
|---|---|
| `configs/patch_sets.yaml`, `visium/patch_sets.py` | the patch sets: folder, pixel size, slide, tissue |
| `visium/visium_a1_inference.py` | the list of models (`RUNS`) and the command for each one; enter your own run folders there |
| `visium/visium_inference.py` | runs all models on all patch sets and skips what is finished |
| `visium/visium_filled_overlays.py` | pictures with filled outlines |
| `visium/visium_slide_coordinates.py` | slide coordinates for the results of YOLO |
| `visium/visium_score.py`, `visium/visium_annotation_consistency.py` | scores against an annotation of the patches, if there is one |

A model that was trained on colour-normalized images reads patches that were normalized in the same way.
