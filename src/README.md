# GeneST code

```text
src/
├── configs/config_v3.yaml        settings of the data: folders, sources, pixel sizes, split, colour, image sets
├── scripts/set_paths.sh          puts your own folders into all files after cloning
│
├── genest/                       shared library, no model code (README)
│   ├── photo/                    training on whole images, shared by Mask R-CNN, Mask2Former and U-Net
│   └── tests/
│
├── preprocessing/                (README)
│   ├── training_data/            list of images, split, resampling, colour normalization
│   ├── checks/                   checks of the image sets
│   └── visium/                   patches of Visium sections: tiles, pixel size, colour normalization
│
├── models/                       one folder per model, each with a README
│   ├── fm/                       pathology foundation models: the GeneST model
│   ├── yolo/  maskrcnn/  mask2former/  unet/
│   ├── dino_yolo_sam/            DINOv3 distillation, YOLO26 and SAM
│   └── ensemble/                 ensembles, test-time augmentation, robustness
│
├── benchmark/                    benchmark table, inference of all models on Visium patches (README)
└── slide_explorer/               viewer and patch selector for very large slides
```

The commands are in the [main README](../README.md) and in the README of each folder. They start in the main folder of the repository, with these settings of the shell:

```bash
PY=<folder of the conda environments>/spatial/bin/python
YPY=<folder of the conda environments>/bench_yolo26/bin/python
export PYTHONPATH=src:src/models PYTHONNOUSERSITE=1
```

## Conventions

- **Names:** U-shaped crypts are the class `Crypt`, O-shaped crypts the class `Gland`. In COCO files they are 1 and 2, in YOLO files 0 and 1.
- **"v3"** in folder names is the version of the data protocol: pixel sizes, split and image sets.
- **Runs:** a training run writes to `runs/<model>/v3/<run>/`. The folder holds its status, logs, settings, checksums, weights and scores.
- **Predictions on new images** go to `results/<model>/v3/<model and images>/<averaged|best|last>/<patch set>/`.
- **Raw data are only read:** `dataset/dataset_raw/` and `dataset/inference_dataset/`. Everything derived goes to `dataset/derived/`.
- **A model that was trained on colour-normalized images** needs new images that are normalized in the same way.

## Tests

The tests are plain Python scripts. Most run on the CPU. Those that read images need the dataset.

```bash
$PY src/genest/tests/test_preprocessing.py
$YPY src/genest/tests/test_evaluation.py
$PY src/models/fm/tests/test_stitch.py
$PY src/models/maskrcnn/tests/test_maskrcnn.py
$YPY src/models/yolo/tests/test_data.py
```
