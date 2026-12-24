"""Trainers of the P0 family: standard Ultralytics training on the native images.

* NativeSegTrainer       P00, P01, P02: Ultralytics' SegmentationTrainer unchanged (square letterbox, shuffled),
                         plus the per-epoch audit (yolo.trainer.EpochAuditMixin).
* NativeStainSegTrainer  P04: the same, plus our stain augmentation (genest.stain_aug.StainAugment, settings from the
                         run's genest.yaml via GENEST_YOLO_CFG, identical to P4's) inserted FIRST in Ultralytics'
                         training transforms: on the loaded image (long side 1024) before the letterbox padding, as P4
                         applies it before placing the image on its glass canvas. Colour only.
Importable module on purpose: Ultralytics pickles the trainer class for multi-GPU training.
"""
import os

import numpy as np
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.segment import SegmentationTrainer

from genest.stain_aug import StainAugment
from yolo.data import load_stain_map
from yolo.trainer import EpochAuditMixin, add_audit, load_genest_cfg


class NativeSegTrainer(EpochAuditMixin, SegmentationTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        add_audit(self)


class StainTransform:
    """Ultralytics transform: stain augmentation of labels['img'] (BGR uint8). Geometry and labels are untouched.
    IHC images (DAB) get the DAB->H&E recolouring option; the uid is the image file's stem."""

    def __init__(self, stain_cfg, stain_of):
        self.stain = StainAugment.from_cfg(stain_cfg)
        self.stain_of = stain_of

    def __call__(self, labels):
        uid = os.path.splitext(os.path.basename(labels.get("im_file", "")))[0]
        rng = np.random.default_rng(int(np.random.randint(0, 2 ** 31 - 1)))    # worker RNG, seeded by Ultralytics
        labels["img"] = self.stain(np.ascontiguousarray(labels["img"]), ihc=self.stain_of.get(uid) == "IHC", rng=rng)
        return labels


class NativeStainSegTrainer(NativeSegTrainer):
    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            cfg = load_genest_cfg()
            if not cfg.get("stain_aug"):
                raise RuntimeError("NativeStainSegTrainer needs a stain_aug block in the run's genest.yaml")
            ds.transforms.insert(0, StainTransform(cfg["stain_aug"], load_stain_map()))   # before the letterbox
        return ds
