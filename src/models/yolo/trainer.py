"""Ultralytics SegmentationTrainer using no-resize, size-grouped, glass-padded whole-image batches (P1-P4).

Importable module on purpose: Ultralytics multi-GPU training pickles the trainer class and re-imports it in each
worker process (PYTHONPATH must include src and src/models). Our settings come from the YAML file named in the
environment variable GENEST_YOLO_CFG (Ultralytics rejects unknown training arguments).
"""
import hashlib
import os
from pathlib import Path

import yaml
from ultralytics.cfg import DEFAULT_CFG
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import RANK, colorstr
from ultralytics.utils.torch_utils import torch_distributed_zero_first, unwrap_model

import yolo.patches  # noqa: F401,E402  memory-safe YOLO26 mask assigner; also applied in multi-GPU workers
from yolo.data import AdaptiveBatchSampler, GroupedBatchSampler, GroupedLoader, NoResizeSegDataset


def load_genest_cfg():
    path = os.environ.get("GENEST_YOLO_CFG")
    if not path:
        raise RuntimeError("GENEST_YOLO_CFG is not set (path to the run's genest settings YAML)")
    with open(path) as f:
        return yaml.safe_load(f)


class EpochAuditMixin:
    """Per epoch: images seen, images per optimizer update, and a hash of the ordered list of image
    files of every training batch (rank 0). Identical hashes in consecutive epochs would reveal a replayed epoch (the
    S2 bug). Works for every trainer: it records in preprocess_batch, which Ultralytics calls once per training batch."""

    def preprocess_batch(self, batch):
        a = self.__dict__.setdefault("_audit", {"h": hashlib.sha256(), "imgs": 0, "batches": 0})
        files = batch.get("im_file") or ()
        for f in files:
            a["h"].update(os.path.basename(str(f)).encode())
        a["h"].update(b"|")
        a["imgs"] += len(files)
        a["batches"] += 1
        return super().preprocess_batch(batch)


def audit_epoch_end(trainer):
    """on_train_epoch_end: write the epoch audit to <run>/run.log and <run>/train/epoch_audit.csv (rank 0 only)."""
    a = trainer.__dict__.pop("_audit", None)
    if a is None or RANK > 0:
        return
    acc = max(int(getattr(trainer, "accumulate", 1) or 1), 1)
    updates = max(a["batches"] / acc, 1e-9)
    digest = a["h"].hexdigest()[:16]
    save_dir = Path(trainer.save_dir)
    csv_path = save_dir / "epoch_audit.csv"
    new = not csv_path.is_file()
    with open(csv_path, "a") as f:
        if new:
            f.write("epoch,batches,images,accumulate,images_per_update,batch_list_sha256_16\n")
        f.write(f"{trainer.epoch + 1},{a['batches']},{a['imgs']},{acc},{a['imgs'] / updates:.2f},{digest}\n")
    import datetime as dt
    with open(save_dir.parent / "run.log", "a") as f:
        f.write(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] epoch {trainer.epoch + 1}: {a['batches']} batches, "
                f"{a['imgs']} images, accumulate {acc} -> {a['imgs'] / updates:.1f} images per update; batch-list hash "
                f"{digest}\n")


def add_audit(trainer):
    """Register the epoch-audit callback once (idempotent; also in multi-GPU workers, which rebuild the trainer)."""
    if audit_epoch_end not in trainer.callbacks["on_train_epoch_end"]:
        trainer.add_callback("on_train_epoch_end", audit_epoch_end)


def set_sampler_epoch(trainer):
    """on_train_epoch_start: give our sampler the epoch on every GPU count (Ultralytics only does it for multi-GPU),
    so batches and augmentation change every epoch, also after --resume."""
    sampler = getattr(getattr(trainer, "train_loader", None), "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(trainer.epoch)


class GenestSegTrainer(EpochAuditMixin, SegmentationTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None):
        super().__init__(cfg, overrides, _callbacks)
        self.genest = load_genest_cfg()
        if set_sampler_epoch not in self.callbacks["on_train_epoch_start"]:
            self.add_callback("on_train_epoch_start", set_sampler_epoch)
        add_audit(self)

    def build_dataset(self, img_path, mode="train", batch=None):
        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        return NoResizeSegDataset(
            img_path=img_path, imgsz=self.args.imgsz, batch_size=batch, augment=mode == "train", hyp=self.args,
            rect=False, cache=self.args.cache or None, single_cls=self.args.single_cls or False, stride=gs, pad=0.0,
            prefix=colorstr(f"{mode}: "), task=self.args.task, classes=self.args.classes, data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0, genest=self.genest)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        assert mode in {"train", "val"}
        with torch_distributed_zero_first(rank):
            dataset = self.build_dataset(dataset_path, mode, batch_size)
        train = mode == "train"
        g = self.genest
        per_gpu = int(g["batch_per_gpu"] if train else g.get("val_batch_per_gpu", g["batch_per_gpu"]))
        world = self.world_size if rank != -1 else 1
        if train and g.get("batching", "grouped") == "adaptive":    # Option 2 (P1_bucket); validation unchanged
            sampler = AdaptiveBatchSampler(
                [lb["shape"] for lb in dataset.labels], True, rank=rank, world=world, seed=self.args.seed,
                stride=int(g.get("canvas_grid", 256)), scale_range=g.get("scale_range", (0.8, 1.2)),
                rot90_p=g.get("rot90_p", 0.5), px_per_step=float(g["px_per_step_mp"]) * 1e6,
                max_per_step=int(g.get("max_per_step", 8)))
            return GroupedLoader(dataset, sampler, workers=self.args.workers, nominal_batch=batch_size)
        sampler = GroupedBatchSampler(
            [lb["shape"] for lb in dataset.labels], per_gpu, train, rank=rank,
            world=self.world_size if rank != -1 else 1, seed=self.args.seed, stride=int(g.get("canvas_grid", 32)),
            scale_range=g.get("scale_range", (0.8, 1.2)), rot90_p=g.get("rot90_p", 0.5),
            size_jitter=g.get("size_jitter", 0.1),
            solo_px=float(g["solo_mp"]) * 1e6 if g.get("solo_mp") else None)
        return GroupedLoader(dataset, sampler, workers=self.args.workers, nominal_batch=batch_size)
