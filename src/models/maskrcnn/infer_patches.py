#!/usr/bin/env python
"""Run a Mask R-CNN run of runs/maskrcnn/v3 on a folder of image patches (e.g. Visium patches) and save the instances in
results/maskrcnn/v3/ (the same files as the foundation model's and YOLO's patch inference).

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  # once per patch folder, CPU: the colour-mapped copies a run trained on the IHC-normalized photos must see
  $PY src/preprocessing/visium/normalize_patches.py --input dataset/inference_dataset/<...> --um-per-px <µm/px>
  # inference
  PYTHONPATH=src:src/models $PY -m maskrcnn.infer_patches --run runs/maskrcnn/v3/<run> --weights avg_epoch020-100 \\
        --input dataset/inference_dataset/<...> --name <name> [--um-per-px <µm/px>] [--slide <slide image>] [--device 0]
"""
import sys
from pathlib import Path

if __package__ in (None, ""):                       # started as a script: behave like `python -m maskrcnn.infer_patches`
    sys.path[:1] = [str(Path(__file__).resolve().parents[2] / "models"), str(Path(__file__).resolve().parents[2])]

from genest.photo.infer_patches import main  # noqa: E402
from maskrcnn.model import SPEC  # noqa: E402

if __name__ == "__main__":
    main(SPEC, __doc__)
