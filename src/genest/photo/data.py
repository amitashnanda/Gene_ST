"""Whole photos of protocol v3 with their instance outlines, for the whole-photo models (training, scoring).

Images are the 0.5 µm/px copies of dataset/derived/v3, never cropped or stretched here; a model makes its own working
image from them (PhotoModel.grids: 1.0 µm/px).

Image set (`variant`, a setting of every run): 'raw' = raw RGB (raw_0.5um); 'reinhard_ihc' = every photo, IHC and
H&E, colour-mapped to the IHC reference (reinhard_ihc_0.5um, the mapping of YOLO run P01).
The outlines and ids always come from the raw set's file, which is also the scoring ground truth; a
normalized set only supplies the pixels. It must hold the same photos, sizes, ids and outlines as the raw set: this is
checked when it is opened.

The same code as src/models/fm/core/data.py (the foundation-model runs), plus the image set."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from .common import gt_file, image_root


def same_as_raw(raw_json, var_json):
    """Problems (list of str; empty = none) if a normalized set's COCO file differs from the raw set's in photos,
    sizes, ids, file names or outlines. The colours are the only thing that may differ."""
    a, b = Path(raw_json).read_bytes(), Path(var_json).read_bytes()
    if a == b:                                    # the usual case: the builder writes the same file into every set
        return []
    A, B = json.loads(a), json.loads(b)
    key = lambda J: {i["id"]: (i["file_name"], i["width"], i["height"], i["extra"]["uid"]) for i in J["images"]}  # noqa: E731
    ann = lambda J: sorted((x["image_id"], x["category_id"], tuple(np.round(np.asarray(x["segmentation"][0], np.float64), 2).tolist()))  # noqa: E731
                           for x in J["annotations"])
    if key(A) != key(B):
        return ["photos, sizes, ids or file names differ"]
    return ["outlines differ"] if ann(A) != ann(B) else []


class WholeImages(torch.utils.data.Dataset):
    """item -> dict(uid, domain, set, group, image: uint8 3 x H x W tensor (RGB), polys: [(category 1|2, N x 2 float32)],
    size05: (H, W) of the 0.5 µm/px image, image_id: id in the COCO ground truth)."""

    def __init__(self, cfg, split, limit=None, variant="raw"):
        self.variant, self.split = variant, split
        self.root = image_root(cfg, variant)                          # where the pixels are read
        self.gt_path = gt_file(cfg, split)                            # outlines, ids: always the raw set's file
        if variant != "raw":
            bad = same_as_raw(self.gt_path, self.root / "coco" / f"{split}.json")
            if bad:
                raise SystemExit(f"{self.root}/coco/{split}.json is not the {split} set of {self.gt_path.parents[1].name}: {'; '.join(bad)}")
        J = json.loads(self.gt_path.read_text())
        anns = {}
        for a in J["annotations"]:
            anns.setdefault(a["image_id"], []).append((int(a["category_id"]), np.asarray(a["segmentation"][0], np.float32).reshape(-1, 2)))
        self.items = [(im, anns.get(im["id"], [])) for im in sorted(J["images"], key=lambda i: i["extra"]["uid"])]
        if limit:
            step = max(1, len(self.items) // limit)
            self.items = self.items[::step][:limit]

    def __len__(self):
        return len(self.items)

    def meta(self, i):
        return self.items[i][0]

    def __getitem__(self, i):
        im, polys = self.items[i]
        bgr = cv2.imread(str(self.root / im["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (im["height"], im["width"]):
            raise FileNotFoundError(f"{self.root / im['file_name']}: missing or not {im['width']} x {im['height']}")
        h, w = bgr.shape[:2]
        ex = im["extra"]
        return dict(uid=ex["uid"], domain=ex["domain"], set=ex["set"], group=ex["group"], image_id=im["id"], size05=(h, w),
                    image=torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1), polys=polys)


def instance_targets(polys, h, w):
    """Instance masks, boxes and classes on the DECODER grid (1.0 µm/px = half of the h x w photo at 0.5 µm/px).
    -> dict(masks N x Hd x Wd uint8, boxes N x 4 float32 (x1, y1, x2, y2), labels N int64 (0 Crypt, 1 Gland))."""
    hd, wd = -(-h // 2), -(-w // 2)
    masks, boxes, labels = [], [], []
    for c, p in polys:
        # rasterized like the evaluation's ground truth (pycocotools), at half the coordinates: OpenCV's fillPoly also
        # fills the outline pixels and would make every mask about half a pixel too large
        q = np.clip(p * 0.5, [0, 0], [wd, hd]).astype(np.float64)
        if len(q) < 3:
            continue
        m = mask_utils.decode(mask_utils.frPyObjects([q.reshape(-1).tolist()], hd, wd))[..., 0]
        ys, xs = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        if len(ys) < 2 or len(xs) < 2:
            continue
        masks.append(m)
        boxes.append([xs[0], ys[0], xs[-1] + 1, ys[-1] + 1])
        labels.append(c - 1)
    if not masks:
        return dict(masks=torch.zeros((0, hd, wd), dtype=torch.uint8), boxes=torch.zeros((0, 4)), labels=torch.zeros((0,), dtype=torch.int64))
    return dict(masks=torch.from_numpy(np.stack(masks)), boxes=torch.tensor(boxes, dtype=torch.float32), labels=torch.tensor(labels, dtype=torch.int64))


def augment(img, polys, rng, zoom=(0.8, 1.2), jitter=0.1):
    """Whole-photo augmentation: zoom (the photo is resampled, never cut), flips, a quarter turn, brightness and
    contrast. img: H x W x 3 uint8; polys: [(category, N x 2 float32 (x, y))]. -> (img, polys), geometry kept in step."""
    h, w = img.shape[:2]
    s = rng.uniform(*zoom)
    w2, h2 = max(32, round(w * s)), max(32, round(h * s))
    if (w2, h2) != (w, h):
        img = cv2.resize(img, (w2, h2), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4)
    f = np.float32([w2 / w, h2 / h])
    polys = [(c, p * f) for c, p in polys]
    if rng.random() < 0.5:                                        # horizontal flip
        img = img[:, ::-1]
        polys = [(c, p * np.float32([-1, 1]) + np.float32([w2, 0])) for c, p in polys]
    if rng.random() < 0.5:                                        # vertical flip
        img = img[::-1]
        polys = [(c, p * np.float32([1, -1]) + np.float32([0, h2])) for c, p in polys]
    if rng.random() < 0.5:                                        # quarter turn (np.rot90): (x, y) -> (y, w - x)
        img = np.rot90(img, 1)
        polys = [(c, np.stack([p[:, 1], w2 - p[:, 0]], 1).astype(np.float32)) for c, p in polys]
    if jitter:
        x = img.astype(np.float32)
        m = x.mean()
        x = ((x - m) * rng.uniform(1 - jitter, 1 + jitter) + m) * rng.uniform(1 - jitter, 1 + jitter)
        img = np.clip(x, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img), polys


class TrainPhotos(torch.utils.data.Dataset):
    """Whole training photos with augmentation and instance targets: zoom +-20 % (the whole photo is resampled, nothing
    is cut), horizontal and vertical flips, 90 degree turns, brightness and contrast +-10 %.
    Index = epoch * 1,000,000 + position, so the augmentation of a photo depends on (seed, epoch, photo) only and not
    on the worker that loads it. H&E photos are listed twice per epoch."""

    def __init__(self, cfg, seed=0, zoom=(0.8, 1.2), jitter=0.1, limit=None, he_twice=True, augment=True, variant="raw"):
        self.base = WholeImages(cfg, "train", limit=limit, variant=variant)
        self.order = list(range(len(self.base)))
        if he_twice:
            self.order += [i for i in self.order if self.base.meta(i)["extra"]["stain"] == "HE"]
        self.seed, self.zoom, self.jitter, self.augment = seed, zoom, jitter, augment

    def __len__(self):
        return len(self.order)

    def epoch_indices(self, epoch):
        rng = np.random.default_rng([self.seed, epoch])
        return [epoch * 1_000_000 + int(k) for k in rng.permutation(len(self.order))]

    def epoch_groups(self, epoch, group=4, chunk=64):
        """The epoch as optimizer steps: lists of `group` photos of similar size (indices as epoch_indices gives them).
        The shuffled order is cut into chunks of `chunk` photos; each chunk is sorted by photo area and cut into groups;
        the groups are then shuffled. Photos that share a step have similar cost, so several GPUs working on one step
        finish together; a chunk is a random sample of the epoch, so a group still mixes sources. The last group is
        completed by repeating its own photos. Depends on (seed, epoch) only."""
        idx = self.epoch_indices(epoch)
        area = lambda i: self.base.meta(self.order[i % 1_000_000])["height"] * self.base.meta(self.order[i % 1_000_000])["width"]  # noqa: E731
        groups = []
        for c in range(0, len(idx), chunk):
            part = sorted(idx[c:c + chunk], key=area)
            groups += [part[g:g + group] for g in range(0, len(part), group)]
        groups = [g + (g * group)[:group - len(g)] for g in groups]
        order = np.random.default_rng([self.seed, epoch, 7]).permutation(len(groups))
        return [groups[int(k)] for k in order]

    def __getitem__(self, index):
        epoch, k = divmod(int(index), 1_000_000)
        it = self.base[self.order[k]]
        img = it["image"].permute(1, 2, 0).numpy()
        polys = it["polys"]
        if self.augment:
            img, polys = augment(img, polys, np.random.default_rng([self.seed, epoch, k]), self.zoom, self.jitter)
        img = np.ascontiguousarray(img)
        h, w = img.shape[:2]
        return dict(uid=it["uid"], domain=it["domain"], image=torch.from_numpy(img).permute(2, 0, 1), target=instance_targets(polys, h, w))


def passthrough(batch):
    return batch[0]


def loader(ds, workers=8):
    """One whole image per step (sizes differ)."""
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=workers, collate_fn=passthrough, persistent_workers=False)
