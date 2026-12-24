# Pathology foundation models: the GeneST model

Environment `spatial`. Runs go to `runs/fm/v3/<encoder>/`, predictions on new images to `results/fm/v3/`.

## How the model works

1. **Encoder.** The image is cut into tiles of 448 px at 0.5 µm per pixel, and a second time at 1.0 µm per pixel. The frozen encoder turns every tile into features. The features are put back into one map of the whole image (`core/stitch.py`).
2. **Adapter.** Features from four depths of the encoder and both scales are joined into a feature pyramid, together with a small branch that reads the RGB image (`core/model.py`).
3. **Head.** Mask2Former predicts a mask, a class and a score for every crypt.

Tiles exist only inside the encoder. The head always sees the whole image, so no crypt is cut.

## Files

| File | What it does |
|---|---|
| `configs/config.yaml` | folders, encoders and pretrained weights with fixed versions |
| `download_weights.py` | downloads the pretrained weights |
| `train.py` | trains a model; averages and scores the weights at the end |
| `evaluate.py` | scores the weights of a run on the validation images |
| `compare.py` | compares two or more runs with a paired bootstrap |
| `average_checkpoints.py`, `average_checkpoint_range.py` | average the saved weights into one file |
| `infer_patches.py` | predicts a folder of image patches |
| `make_overlays.py` | draws stored predictions on the images |
| `core/` | encoders, tiling, adapters, heads, data, scoring |
| `probes/` | quick tests of encoders and scales with one linear layer |
| `audits/` | effect of the tiling on the predictions; pictures of the tiles |
| `tests/` | tests; `test_memory.py` needs a GPU |

## Train the GeneST model

```bash
$PY src/models/fm/download_weights.py
$PY src/models/fm/train.py --encoder hibou_l --tile 448 --um-coarse 1.0 --head mask2former \
    --epochs 100 --patience 30 --devices 0,1,2,3 --tag s0 --seed 0
$PY src/models/fm/train.py --resume runs/fm/v3/hibou_l/<run> --devices 0,1,2,3        # continue a run that was cut off
```

## Other experiments

The options are changed or added to the command above.

| Experiment | Options |
|---|---|
| UNI or UNI2-h as the encoder | `--encoder uni` or `--encoder uni2_h` |
| one scale only | without `--um-coarse 1.0` |
| ViT-Adapter-style adapter | `--adapter vit` |
| colour-normalized images | `--variant reinhard_ihc`, `--variant reinhard_stain` or `--variant reinhard_he_fix` |
| LoRA | second stage, with `--lora-rank 16 --lora-alpha 16 --lora-dropout 0.1 --enc-lr 1e-4 --enc-chunk 16` |
| fine-tuning of the whole encoder | second stage, with `--unfreeze-from 1 --layer-decay 0.9 --enc-lr 1e-5 --enc-chunk 16` |
| control for both | second stage without further options |
| training on all labelled images | `--train-all --fixed-epochs --no-eval --val-every 25`, then `average_checkpoint_range.py --run <run> --first 20 --last 70` |

**Second stage** means that training continues from a finished GeneST model with a small learning rate:

```bash
$PY src/models/fm/train.py --encoder hibou_l --tile 448 --um-coarse 1.0 --head mask2former \
    --init-from runs/fm/v3/hibou_l/<run>/weights/best.pt --lr 1e-5 --epochs 40 --patience 15 \
    --val-every 5 --save-every 5 --avg-first-epoch 1 --devices 0,1,2,3 --tag s0 --seed 0 <options of the table>
```

## Score and compare

```bash
$PY src/models/fm/evaluate.py --run runs/fm/v3/hibou_l/<run> --checkpoints --device 0
$PY src/models/fm/compare.py --ref "A=<run>:avg_epoch020-070" --arm "B=<run>:<weights>" --name <name>
```

`compare.py` also reads the runs of the other models.

## Predict new images

```bash
$PY src/models/fm/infer_patches.py --run runs/fm/v3/hibou_l/<run> --weights avg_epoch020-070 \
    --input <folder of patches> --um-per-px <pixel size> --slide <slide image> --name <model>/averaged/<patch set> --device 0
```

| Output | Content |
|---|---|
| `predictions.json` | every detection with a score of 0.05 or more, masks in patch pixels |
| `detections.csv` | detections above the thresholds of the run, with area, length and slide coordinates |
| `detections_merged.csv`, `*_merged.geojson` | the same without duplicates from overlapping patches; the GeoJSON opens in QuPath |
| `overlays/`, `slide_overview.jpg`, `summary.md` | pictures and counts |

**Duplicates:** two outlines from different patches count as one crypt if they cover the same area, or if at least half of the smaller one lies in the other.

## Scale probes

These tests rank encoders and pixel sizes without training a whole model.

```bash
$PY src/models/fm/probes/probe_tokens.py --encoder hibou_l --tile 448 --um 0.5 --device 0           # one scale
$PY src/models/fm/probes/probe_two_scales.py --encoder hibou_l --tile 448 --device 0                # two scales together
```

`probe_scales.py` compares 42 sets of scales. It runs in the stages `init`, `cells`, `fit`, `score` and `report`, one after the other, each with `--stage <name> --run <run folder> --tmp <scratch folder> --encoder <name>`.
