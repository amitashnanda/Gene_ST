# YOLO26-seg

YOLO26m-seg from COCO weights, trained with Ultralytics 8.4.215. Environment `bench_yolo26`. The download of the COCO weights is described in [`env/README.md`](../../../env/README.md).

## Experiments (`configs/experiments_v3.yaml`)

| Name | Images | Colour | GPUs |
|---|---|---|---|
| P00 | original pixels, long side of 1,024 px | raw RGB | 1 |
| P01 | the same | normalized to the IHC reference | 1 |
| P02 | the same | normalized to the H&E target | 1 |
| P04 | the same | raw RGB with stain augmentation | 1 |
| P1 to P4 | whole images at 0.5 µm per pixel, grouped by size | as P00, P01, P02, P04 | 4, with 80 GB each |

- Up to 200 epochs. Training stops after 50 epochs without improvement.
- Only flips and small changes of brightness are used. Mosaic, mixup, cropping and rotation are off, because they cut crypts.

## Train

```bash
bash src/models/yolo/scripts/run.sh P00 0 --tag s0 --seed 0                     # training on GPU 0
bash src/models/yolo/scripts/run.sh P00 0 --smoke large                         # short test with the largest images
bash src/models/yolo/scripts/run.sh P00 cpu --smoke small                       # short test without a GPU
bash src/models/yolo/scripts/run.sh P00 0 --resume runs/yolo/v3/<run>           # continue a run that was cut off
```

`run.sh` starts the training in the background and prints the run folder. The file `STATUS` in this folder says how far it is.

## Score

```bash
$YPY -m yolo.average_checkpoints --run runs/yolo/v3/<run>                                                     # mean of the saved weights
$YPY -m yolo.evaluate --run runs/yolo/v3/<run> --weights best last avg_epoch<a>-<b> --device 0 --iou 0.7
$YPY -m yolo.evaluate --run runs/yolo/v3/<run> --checkpoints --devices 0 --iou 0.7                            # every saved epoch
$YPY -m yolo.compare --ref A=runs/yolo/v3/<run> --arm B=runs/yolo/v3/<run>
```

`--iou 0.7` is the overlap at which Ultralytics removes duplicate boxes in its own validation. The scores then go to `eval_iou0.7/`.

## Predict new images

```bash
$YPY -m yolo.infer --run runs/yolo/v3/<run> --weights avg_epoch<a>-<b> --input <folder of patches> --um-per-px <pixel size> --device 0
$YPY -m yolo.export_visium --result results/yolo/v3/<result> --slide <slide image> --slide-um-per-px <pixel size>       # outlines in slide pixels
```

P01 and P02 need patches that are normalized first: `src/preprocessing/visium/normalize_patches.py`.

## Files

| File | What it does |
|---|---|
| `train.py`, `scripts/run.sh` | run folder, training, scoring |
| `native_trainer.py` | training of P00 to P04 |
| `trainer.py`, `data.py` | training of P1 to P4: images of similar size together, no cropping |
| `patches.py` | a version of the YOLO26 mask assignment that needs less memory and gives the same result |
| `predict.py`, `evaluate.py`, `compare.py`, `average_checkpoints.py` | prediction, scoring, comparison, averaged weights |
| `infer.py`, `export_visium.py` | prediction of patches; one file per slide |
| `tests/` | tests |
