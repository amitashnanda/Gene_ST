# Mask R-CNN, ResNet-50-FPN v2

Environment `spatial`.

- **Model:** torchvision `maskrcnn_resnet50_fpn_v2` from COCO weights. The two class layers are new.
- **Input:** the whole image at 1.0 µm per pixel. Nothing is cropped or resized.
- **Images:** `--variant raw` reads raw RGB, `--variant reinhard_ihc` the images normalized to the IHC reference (default).
- **Training:** the whole ResNet is trained, at a tenth of the learning rate. Up to 200 epochs; training stops after 50 epochs without improvement. All settings are in `configs/config.yaml`.

```bash
bash src/models/maskrcnn/scripts/run.sh 0,1,2,3 --variant raw --tag s0 --seed 0           # training on four GPUs, in the background
bash src/models/maskrcnn/scripts/run.sh 0,1,2,3 --resume runs/maskrcnn/v3/<run>           # continue a run that was cut off
$PY -m maskrcnn.evaluate --run runs/maskrcnn/v3/<run> --checkpoints --devices 0,1,2,3     # scores of all weights files
$PY -m maskrcnn.infer_patches --run runs/maskrcnn/v3/<run> --weights avg_epoch<a>-<b> --input <folder of patches> --um-per-px <pixel size> --device 0
$PY src/models/maskrcnn/tests/test_maskrcnn.py                                            # tests on the CPU
```

| File | What it does |
|---|---|
| `model.py` | the model: loss, prediction, masks in the frame of the image |
| `train.py`, `evaluate.py`, `infer_patches.py`, `average_checkpoints.py` | start the shared code in `src/genest/photo/` with this model |
| `scripts/run.sh` | starts a training run |

**Run folder** `runs/maskrcnn/v3/r50fpn_<images>_<tag>_<time>/`: `STATUS`, logs, `run_config.yaml` with settings and checksums, `history.csv`, `weights/` and `eval/` with `summary.md`.
