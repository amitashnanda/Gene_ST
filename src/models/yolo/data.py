"""Whole images at their own size, in size-grouped batches padded with glass grey.

* No resize to a fixed size and no crop: every image keeps its size (0.5 µm/px datasets).
* `GroupedBatchSampler` groups images of similar size and orientation; each batch gets one canvas = the batch's
  maximum height x width, rounded up to a multiple of 32 (computed after the batch's scale and rotation).
* Train (`GenestTrainTransform`): one scale factor (whole-image resize) and one extra 90° turn per batch; per image
  random flips, optional stain augmentation (P4: genest.stain_aug, colour only, see genest/stain_aug.py),
  brightness/contrast and a random position inside the canvas; labels move with the image.
* Val: original size and orientation, top-left in the canvas, so Ultralytics maps predictions back with
  ratio_pad ((1, 1), (0, 0)) and crops the padding.
Per-batch parameters travel with each index: the sampler yields lists of (index, params) tuples.
"""
import csv
import math
import os

import cv2
import numpy as np
from torch.utils.data import DataLoader
from ultralytics.data.augment import Compose, Format, LetterBox
from ultralytics.data.dataset import YOLODataset

from genest.stain_aug import StainAugment

GLASS = 240


def load_stain_map():
    """uid -> 'IHC' or 'HE' from dataset/derived/tables/manifest.csv (for the IHC-only DAB recolouring)."""
    from genest.config import derived, load_config
    with open(derived(load_config(), "tables", "manifest.csv")) as f:
        return {r["uid"]: r["stain"] for r in csv.DictReader(f)}


def scaled_size(h, w, s):
    """Size after a whole-image resize by s (the sampler and the transform must agree exactly)."""
    return (max(1, round(h * s)), max(1, round(w * s))) if s != 1 else (h, w)


class GroupedBatchSampler:
    """Yields batches of (index, params) for whole-image training or validation.

    shapes_hw: (h, w) of every dataset index. Train: portrait images are turned to landscape (k = 1), images are
    sorted by (short, long) side with a small random jitter, cut into batches, the batch order is shuffled, and
    every rank gets the same number of batches (random repeats pad the last round); the batch list is identical on
    every rank (disjoint slices). Multi-GPU balance: batches are sorted by work (pixels), cut into groups of `world`
    similar batches, the groups are shuffled, and each rank takes one batch of every group, so the GPUs of one step
    get similar work; the batch scale is shared by all ranks of a step, the turn and per-image seeds are per rank.
    solo_px: images with more pixels than this get a batch of their own (train and val): two of the largest images
    at scale 1.2 need ~75 GB on one GPU (P1 GPU smoke). The batch count stays the same every epoch.
    stride: canvas sides are rounded up to a multiple of it. A coarse grid (P1: 256) keeps the number of distinct
    canvas sizes small: cuDNN builds new kernel plans for every new input size (~5 s per new size),
    which made the 32-px grid ~20x slower. Val: sorted by (h, w), no rotation or scaling, batches
    split across ranks without repeats."""

    def __init__(self, shapes_hw, batch_size, train, rank=-1, world=1, seed=0, stride=32, scale_range=(0.8, 1.2),
                 rot90_p=0.5, size_jitter=0.1, solo_px=None):
        self.shapes = np.asarray(shapes_hw, dtype=np.int64).reshape(-1, 2)
        self.n, self.bs, self.train = len(self.shapes), int(batch_size), bool(train)
        self.rank, self.world = max(rank, 0), max(world, 1)
        self.seed, self.stride, self.epoch = seed, stride, 0
        self._epoch_given, self._passes = False, 0
        self.scale_range, self.rot90_p, self.size_jitter = tuple(scale_range), rot90_p, size_jitter
        area = self.shapes[:, 0] * self.shapes[:, 1]
        self.solo = area > solo_px if solo_px else np.zeros(self.n, bool)
        n_solo = int(self.solo.sum())
        nb = n_solo + math.ceil((self.n - n_solo) / self.bs)
        if self.train:
            nb += (-nb) % self.world
            self.nb = nb // self.world
        else:
            self.nb = len(range(self.rank, nb, self.world))
        self.nb_total = nb

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
        self._epoch_given = True

    def _start_pass(self):
        """Ultralytics calls set_epoch() only in multi-GPU training (engine/trainer.py: `if RANK != -1`). Without it
        every epoch would replay epoch 0's batches and augmentation (the 1-GPU runs did). The trainer
        sets the epoch through a callback; as a fallback, a pass without set_epoch() moves to the next epoch."""
        if not self._epoch_given and self._passes:
            self.epoch += 1
        self._epoch_given = False
        self._passes += 1

    def __len__(self):
        return self.nb

    def batches(self, rng):
        h, w = self.shapes[:, 0].astype(float), self.shapes[:, 1].astype(float)
        rest = np.flatnonzero(~self.solo)
        if self.train:
            short, long = np.minimum(h, w)[rest], np.maximum(h, w)[rest]
            j = rng.uniform(1 - self.size_jitter, 1 + self.size_jitter, len(rest))
            order = rest[np.lexsort((long * j, short * j))]
        else:
            order = rest[np.lexsort((w[rest], h[rest]))]
        out = [order[i:i + self.bs] for i in range(0, len(order), self.bs)]
        out += [np.array([i]) for i in np.flatnonzero(self.solo)]
        if self.train:
            while len(out) < self.nb_total:
                out.append(out[int(rng.integers(len(out)))])
            if self.world > 1:                       # similar work for the GPUs of one step
                lng, sht = np.maximum(h, w), np.minimum(h, w)
                work = np.array([len(b) * lng[b].max() * sht[b].max() for b in out]) * rng.uniform(0.97, 1.03, len(out))
                srt = np.argsort(work, kind="stable")
                groups = [srt[k:k + self.world] for k in range(0, len(srt), self.world)]
                rng.shuffle(groups)
                out = [out[j] for grp in groups for j in grp]
            else:
                rng.shuffle(out)
        return out

    def __iter__(self):
        if self.train:
            self._start_pass()
        rng = np.random.default_rng([self.seed, self.epoch])
        mine = self.batches(rng)[self.rank::self.world]
        shared = np.random.default_rng([self.seed, self.epoch, 7919])        # same scale on every rank of a step
        rng = np.random.default_rng([self.seed, self.epoch, self.rank])      # per-rank turns and image seeds
        for b in mine:
            s = float(shared.uniform(*self.scale_range)) if self.train else 1.0
            kb = int(rng.random() < self.rot90_p) if self.train else 0
            items, hs, ws = [], [], []
            for i in b:
                h, w = (int(x) for x in self.shapes[i])
                k = ((1 if (self.train and h > w) else 0) + kb) % 4
                hh, ww = scaled_size(h, w, s)
                if k % 2:
                    hh, ww = ww, hh
                hs.append(hh)
                ws.append(ww)
                items.append((int(i), k))
            H = math.ceil(max(hs) / self.stride) * self.stride
            W = math.ceil(max(ws) / self.stride) * self.stride
            base = int(rng.integers(2 ** 31))
            yield [(i, {"H": H, "W": W, "k": k, "s": s, "seed": base + n}) for n, (i, k) in enumerate(items)]


class AdaptiveBatchSampler(GroupedBatchSampler):
    """Option 2 (training only): size buckets with an adaptive number of images per step.

    Bucket = an image's landscape size at the largest scale (scale_range[1]), in canvas-grid cells. Images sorted by
    bucket are packed greedily: a batch takes the next image while (n + 1) x canvas <= px_per_step and
    n < max_per_step (canvas = the batch's largest bucket sides); images above the budget train alone. Small images
    therefore train many per step and large ones alone, so every step holds a similar number of pixels.
    Each epoch the images inside a bucket are shuffled: batch contents change, the packing (and so the number of
    batches, which the trainer and multi-GPU training need fixed) does not. Everything else as GroupedBatchSampler:
    the shared per-step scale, turns, the canvas from the actual scaled sizes rounded to the grid, and the
    balancing of the GPUs of a step."""

    def __init__(self, shapes_hw, train=True, rank=-1, world=1, seed=0, stride=256, scale_range=(0.8, 1.2),
                 rot90_p=0.5, px_per_step=16e6, max_per_step=8):
        assert train, "AdaptiveBatchSampler is for training; validation uses GroupedBatchSampler"
        super().__init__(shapes_hw, 1, True, rank=rank, world=world, seed=seed, stride=stride,
                         scale_range=scale_range, rot90_p=rot90_p, size_jitter=0.0)
        self.px_per_step, self.max_per_step = float(px_per_step), int(max_per_step)
        h, w = self.shapes[:, 0], self.shapes[:, 1]
        hi = max(self.scale_range)
        self.cell_s = np.ceil(np.minimum(h, w) * hi / self.stride).astype(np.int64)
        self.cell_l = np.ceil(np.maximum(h, w) * hi / self.stride).astype(np.int64)
        layout = self._pack(np.lexsort((self.cell_l, self.cell_s)))
        nb = len(layout) + (-len(layout)) % self.world
        self.nb_total, self.nb = nb, nb // self.world
        self.mean_images = self.n / len(layout)

    def _pack(self, order):
        out, cur, ms, ml = [], [], 0, 0
        cell_px = self.stride * self.stride
        for i in order:
            s2, l2 = max(ms, self.cell_s[i]), max(ml, self.cell_l[i])
            if cur and ((len(cur) + 1) * s2 * l2 * cell_px > self.px_per_step or len(cur) >= self.max_per_step):
                out.append(np.array(cur))
                cur, s2, l2 = [], self.cell_s[i], self.cell_l[i]
            cur.append(int(i))
            ms, ml = s2, l2
        if cur:
            out.append(np.array(cur))
        return out

    def batches(self, rng):
        order = np.lexsort((rng.random(self.n), self.cell_l, self.cell_s))   # random order inside each bucket
        out = self._pack(order)
        while len(out) < self.nb_total:
            out.append(out[int(rng.integers(len(out)))])
        if self.world > 1:                       # similar work for the GPUs of one step
            work = np.array([len(b) * self.cell_s[b].max() * self.cell_l[b].max() for b in out], float)
            srt = np.argsort(work * rng.uniform(0.97, 1.03, len(out)), kind="stable")
            groups = [srt[k:k + self.world] for k in range(0, len(srt), self.world)]
            rng.shuffle(groups)
            out = [out[j] for grp in groups for j in grp]
        else:
            rng.shuffle(out)
        return out


def rot90_instances(inst, k, w, h):
    """Turn denormalized xyxy instances by k x 90° counter-clockwise, like np.rot90(img, k). Returns new (w, h)."""
    seg, bb = inst.segments.copy(), inst.bboxes.copy()
    for _ in range(k % 4):
        if len(seg):
            seg = np.stack([seg[..., 1], w - seg[..., 0]], -1)
        bb = np.stack([bb[:, 1], w - bb[:, 2], bb[:, 3], w - bb[:, 0]], -1)
        w, h = h, w
    inst.update(bb, seg)
    return w, h


class GenestTrainTransform:
    """Scale (batch), 90° turns (portrait->landscape + batch), flips, brightness/contrast, random placement on a
    glass canvas. Expects labels with 'img' (H, W, C uint8), 'instances' (normalized), 'genest' batch params."""

    def __init__(self, cfg, stain_of=None):
        self.flip_p = float(cfg.get("flip_p", 0.5))
        self.stain = StainAugment.from_cfg(cfg["stain_aug"]) if cfg.get("stain_aug") else None
        self.stain_of = stain_of or {}
        self.brightness = float(cfg.get("brightness", 0.1))
        self.contrast = float(cfg.get("contrast", 0.1))

    def __call__(self, labels):
        bp = labels.pop("genest")
        rng = np.random.default_rng(bp["seed"])
        img, inst = labels["img"], labels["instances"]
        h, w = img.shape[:2]
        inst.convert_bbox("xyxy")
        inst.denormalize(w, h)
        if bp["s"] != 1:
            h2, w2 = scaled_size(h, w, bp["s"])
            img = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA if bp["s"] < 1 else cv2.INTER_LINEAR)
            inst.scale(w2 / w, h2 / h)
            h, w = h2, w2
        if bp["k"]:
            img = np.rot90(img, bp["k"])
            w, h = rot90_instances(inst, bp["k"], w, h)
        if rng.random() < self.flip_p:
            img = img[:, ::-1]
            inst.fliplr(w)
        if rng.random() < self.flip_p:
            img = img[::-1]
            inst.flipud(h)
        img = np.ascontiguousarray(img)
        if self.stain is not None:                 # P4: colour only; returns a new array (never the cached image)
            uid = os.path.splitext(os.path.basename(labels.get("im_file", "")))[0]
            img = self.stain(img, ihc=self.stain_of.get(uid) == "IHC",
                             rng=np.random.default_rng([bp["seed"], 7]))   # own stream: P4 geometry = P1's
        if self.brightness or self.contrast:
            b = rng.uniform(1 - self.brightness, 1 + self.brightness)
            c = rng.uniform(1 - self.contrast, 1 + self.contrast)
            f = img.astype(np.float32)
            m = f.mean()
            img = np.clip(np.rint((f - m) * c + m * b), 0, 255).astype(np.uint8)
        H, W = bp["H"], bp["W"]
        assert h <= H and w <= W, f"image {h}x{w} does not fit canvas {H}x{W}"
        oy, ox = int(rng.integers(0, H - h + 1)), int(rng.integers(0, W - w + 1))
        canvas = np.full((H, W, img.shape[2]), GLASS, np.uint8)
        canvas[oy:oy + h, ox:ox + w] = img
        inst.add_padding(ox, oy)
        labels["img"], labels["instances"], labels["resized_shape"] = canvas, inst, (H, W)
        return labels


class NoResizeSegDataset(YOLODataset):
    """YOLODataset that never resizes images and takes (index, batch params) from GroupedBatchSampler."""

    def __init__(self, *args, genest=None, **kwargs):
        self.genest = dict(genest or {})
        self.stain_of = load_stain_map() if self.genest.get("stain_aug") else {}
        super().__init__(*args, **kwargs)

    def load_image(self, i, rect_mode=True, resize_short=False):
        im = self.ims[i]
        if im is None:
            im = self._load_source(i)
            if im.ndim == 2:
                im = im[..., None]
            return im, im.shape[:2], im.shape[:2]
        return self.ims[i], self.im_hw0[i], self.im_hw[i]

    def build_transforms(self, hyp=None):
        if self.augment:
            t = Compose([GenestTrainTransform(self.genest, self.stain_of)])
        else:
            t = Compose([LetterBox(new_shape=self.imgsz, scaleup=False, center=False, padding_value=GLASS)])
        t.append(Format(bbox_format="xywh", normalize=True, return_mask=self.use_segments,
                        return_keypoint=self.use_keypoints, return_obb=self.use_obb, batch_idx=True,
                        mask_ratio=hyp.mask_ratio, mask_overlap=hyp.overlap_mask, bgr=0.0))
        return t

    def close_mosaic(self, hyp):
        pass

    def __getitem__(self, index):
        i, bp = index if isinstance(index, tuple) else (index, None)
        label = self.get_image_and_label(i)
        if bp is not None:
            if self.augment:
                label["genest"] = bp
            else:
                label["rect_shape"] = (bp["H"], bp["W"])
        elif self.augment:
            h, w = label["img"].shape[:2]
            label["genest"] = {"H": math.ceil(h / 32) * 32, "W": math.ceil(w / 32) * 32, "k": 0, "s": 1.0,
                               "seed": int(i)}
        return self.transforms(label)


class GroupedLoader:
    """DataLoader wrapper with the attributes the Ultralytics trainer reads (sampler.set_epoch, batch_size, ...)."""

    def __init__(self, dataset, sampler, workers, nominal_batch, pin_memory=True):
        self.dataset, self.sampler = dataset, sampler
        self.batch_size, self.drop_last = int(nominal_batch), False
        self.num_workers = int(workers) if len(sampler) > 1 else 0
        self._pin = pin_memory
        self._loader = self._make()

    def _make(self):
        kw = {"prefetch_factor": 2, "persistent_workers": True} if self.num_workers else {}
        return DataLoader(self.dataset, batch_sampler=self.sampler, num_workers=self.num_workers,
                          collate_fn=YOLODataset.collate_fn, pin_memory=self._pin, **kw)

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        return iter(self._loader)

    def reset(self):
        pass

    def close(self):
        self._loader = None
