# Mask2Former, Swin-T

Environment `spatial`.

- **Model:** Mask2Former of the Hugging Face library with its own Swin-T backbone, from [COCO weights](https://huggingface.co/facebook/mask2former-swin-tiny-coco-instance). It has 200 queries, enough for the image with the most crypts.
- **Input:** the whole image at 1.0 µm per pixel. Nothing is cropped or resized.
- **Images:** `--variant raw` reads raw RGB, `--variant reinhard_ihc` the images normalized to the IHC reference (default).
- **Training:** the backbone is trained at a tenth of the learning rate. Up to 200 epochs; training stops after 50 epochs without improvement. All settings are in `configs/config.yaml`.
- **Precision:** the backbone runs in mixed precision. The decoders and the losses run in 32 bit, because positions in large images lose accuracy otherwise.

```bash
bash src/models/mask2former/scripts/run.sh 0,1,2,3 --variant raw --tag s0 --seed 0              # training on four GPUs, in the background
bash src/models/mask2former/scripts/run.sh 0,1,2,3 --resume runs/mask2former/v3/<run>           # continue a run that was cut off
$PY -m mask2former.evaluate --run runs/mask2former/v3/<run> --checkpoints --devices 0,1,2,3     # scores of all weights files
$PY -m mask2former.infer_patches --run runs/mask2former/v3/<run> --weights avg_epoch<a>-<b> --input <folder of patches> --um-per-px <pixel size> --device 0
$PY src/models/mask2former/tests/test_mask2former.py                                            # tests on the CPU
```

| File | What it does |
|---|---|
| `model.py` | the model: loss, prediction, masks in the frame of the image |
| `train.py`, `evaluate.py`, `infer_patches.py`, `average_checkpoints.py` | start the shared code in `src/genest/photo/` with this model |
| `scripts/run.sh` | starts a training run |

The run folder has the same files as that of [Mask R-CNN](../maskrcnn/README.md).
