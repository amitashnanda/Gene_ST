# U-Net, ResNet-50

Environment `spatial`.

- **Method:** the network gives every pixel one of four classes: background, crypt, gland or boundary. The boundary is a band of 3 px inside the edge of every crypt, so that touching crypts come apart. Connected pixels of one class then become one crypt, which is grown back over its boundary. Its score is the mean probability of its class.
- **Model:** a ResNet-50 encoder with ImageNet weights and a U-Net decoder. Loss: cross-entropy and Dice.
- **Input:** the whole image at 1.0 µm per pixel. Nothing is cropped.
- **Images:** `--variant raw` reads raw RGB, `--variant reinhard_ihc` the images normalized to the IHC reference (default).
- **Training:** the encoder is trained at a tenth of the learning rate. Up to 200 epochs; training stops after 50 epochs without improvement. All settings are in `configs/config.yaml`.

```bash
bash src/models/unet/scripts/run.sh 0,1,2,3 --variant raw --tag s0 --seed 0           # training on four GPUs, in the background
bash src/models/unet/scripts/run.sh 0,1,2,3 --resume runs/unet/v3/<run>               # continue a run that was cut off
$PY -m unet.evaluate --run runs/unet/v3/<run> --checkpoints --devices 0,1,2,3         # scores of all weights files
$PY -m unet.infer_patches --run runs/unet/v3/<run> --weights avg_epoch<a>-<b> --input <folder of patches> --um-per-px <pixel size> --device 0
$PY src/models/unet/tests/test_unet.py                                                # tests on the CPU
```

| File | What it does |
|---|---|
| `model.py` | class map, rule for the crypts, network, loss, prediction |
| `train.py`, `evaluate.py`, `infer_patches.py`, `average_checkpoints.py` | start the shared code in `src/genest/photo/` with this model |
| `scripts/run.sh` | starts a training run |

The run folder has the same files as that of [Mask R-CNN](../maskrcnn/README.md).
