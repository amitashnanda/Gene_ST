"""Whole images of protocol v3 with their instance outlines, for src/models/fm (probe, training, inference).

Images are the 0.5 µm/px copies of dataset/derived/v3 (never cropped or stretched here): the raw RGB set by default;
`variant` names another image set of the same photos (reinhard_ihc: every photo colour-mapped to the IHC reference;
reinhard_he: every photo to the H&E target; reinhard_stain: every photo to the target of its OWN stain, IHC photos to
the IHC reference and H&E photos to the H&E target; reinhard_he_fix: as reinhard_he. The last two carry the black-mark
fix and were put together by src/preprocessing/training_data/build_stain_sets.py).
Outlines and the ground-truth file are ALWAYS the raw set's: another image set is refused unless its own COCO file is
byte for byte the raw one (same photos, sizes, ids and outlines; only the colours differ). `scale` gives the working
pixel size as a factor of the image: 1.0 = 0.5 µm/px, 0.5 = 1.0 µm/px (area averaging; outlines scaled with the
realized per-axis factors)."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils

from common import data_cfg

LABELS = {0: "background", 1: "crypt", 2: "gland", 3: "edge"}
VARIANTS = ("raw", "reinhard_ihc", "reinhard_he", "reinhard_stain", "reinhard_he_fix")   # image sets at 0.5 µm/px (config_v3.yaml `variants`)


def image_root(cfg, variant="raw"):
    """Folder of an image set of protocol v3."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown image set {variant!r}; known: {', '.join(VARIANTS)}")
    d = data_cfg(cfg)
    return Path(d["paths"]["derived"]) / d["variants"][variant]


class WholeImages(torch.utils.data.Dataset):
    """item -> dict(uid, domain, set, group, image: uint8 3 x H x W tensor (RGB), polys: [(category 1|2, N x 2 float32)],
    size05: (H, W) of the 0.5 µm/px image, image_id: id in the COCO ground truth)."""

    def __init__(self, cfg, split, scale=1.0, uids=None, limit=None, patch=None, variant="raw"):
        """patch: if given, items also hold 'labels' (cell_labels at the working scale) and, when scale != 1,
        'labels05' (cell_labels of the 0.5 µm/px image, the common grid for comparing working scales).
        variant: the image set the pixels come from (see the module text); `gt_path` is the raw set's file in any case."""
        self.variant = variant
        self.root = image_root(cfg, variant)
        splits = split.split("+")                                        # "train", "val" or several joined: "train+val" = every photo (train.py --train-all)
        self.items = []
        for n_split, one in enumerate(splits):
            gt_path = image_root(cfg, "raw") / "coco" / f"{one}.json"
            if n_split == 0:
                self.gt_path = gt_path
            raw_bytes = gt_path.read_bytes()
            if variant != "raw":
                own = self.root / "coco" / f"{one}.json"
                if not own.is_file() or own.read_bytes() != raw_bytes:
                    raise SystemExit(f"image set {variant}: {own} is missing or is not byte for byte the raw set's {gt_path.name}; "
                                     "its photos or outlines may differ, so it is not used")
            J = json.loads(raw_bytes)
            anns = {}
            for a in J["annotations"]:
                anns.setdefault(a["image_id"], []).append((int(a["category_id"]), np.asarray(a["segmentation"][0], np.float32).reshape(-1, 2)))
            self.items += [(im, anns.get(im["id"], [])) for im in sorted(J["images"], key=lambda i: i["extra"]["uid"])]
        if len(splits) > 1:                                              # one list in the order of the photo ids; image ids of the splits overlap, the photo uids do not
            self.items.sort(key=lambda x: x[0]["extra"]["uid"])
        if uids is not None:
            keep = set(uids)
            self.items = [x for x in self.items if x[0]["extra"]["uid"] in keep]
        if limit:
            step = max(1, len(self.items) // limit)
            self.items = self.items[::step][:limit]
        self.scale, self.split, self.patch = float(scale), split, patch

    def __len__(self):
        return len(self.items)

    def meta(self, i):
        return self.items[i][0]

    def __getitem__(self, i):
        im, polys = self.items[i]
        polys05 = polys
        bgr = cv2.imread(str(self.root / im["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (im["height"], im["width"]):
            raise FileNotFoundError(f"{im['file_name']}: missing or not {im['width']} x {im['height']}")
        h, w = bgr.shape[:2]
        sx = sy = 1.0
        if self.scale != 1.0:
            w2, h2 = max(1, round(w * self.scale)), max(1, round(h * self.scale))
            bgr = cv2.resize(bgr, (w2, h2), interpolation=cv2.INTER_AREA if self.scale < 1 else cv2.INTER_LANCZOS4)
            sx, sy = w2 / w, h2 / h
            polys = [(c, p * np.float32([sx, sy])) for c, p in polys]
        ex = im["extra"]
        out = dict(uid=ex["uid"], domain=ex["domain"], set=ex["set"], group=ex["group"], image_id=im["id"], size05=(h, w),
                   image=torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1), polys=polys)
        if self.patch:
            out["labels"] = torch.from_numpy(cell_labels(polys, bgr.shape[0], bgr.shape[1], self.patch))
            if self.scale != 1.0:
                out["labels05"] = torch.from_numpy(cell_labels(polys05, h, w, self.patch))
        return out


def cell_labels(polys, h, w, patch):
    """Label of every patch cell of an h x w image: 3 = the cell contains an instance outline (edge), else 1 / 2 = more
    than half of it is crypt / gland, else 0. -> int64 array ceil(h/patch) x ceil(w/patch)."""
    hp, wp = -(-h // patch), -(-w // patch)
    H, W = hp * patch, wp * patch
    cls = np.zeros((2, H, W), np.uint8)
    edge = np.zeros((H, W), np.uint8)
    for c, p in polys:
        q = np.round(p * 16).astype(np.int32)
        cv2.fillPoly(cls[c - 1], [q], 1, lineType=cv2.LINE_8, shift=4)
        cv2.polylines(edge, [q], True, 1, thickness=1, lineType=cv2.LINE_8, shift=4)
    cov = cls.reshape(2, hp, patch, wp, patch).mean(axis=(2, 4))
    e = edge.reshape(hp, patch, wp, patch).max(axis=(1, 3))
    lab = np.zeros((hp, wp), np.int64)
    lab[cov[0] > 0.5] = 1
    lab[cov[1] > 0.5] = 2
    lab[e > 0] = 3
    return lab


def instance_targets(polys, h, w, scale=0.5):
    """Instance masks, boxes and classes on the DECODER grid: scale 0.5 = 1.0 µm/px, half of the h x w photo at
    0.5 µm/px (the default); scale 1.0 = the photo's own grid (a decoder at 0.5 µm/px, InstanceModel um_dec).
    -> dict(masks N x Hd x Wd uint8, boxes N x 4 float32 (x1, y1, x2, y2), labels N int64 (0 Crypt, 1 Gland))."""
    if scale not in (0.5, 1.0):
        raise ValueError(f"decoder grid as a factor of the photo: 0.5 (1.0 µm/px) or 1.0 (0.5 µm/px), not {scale}")
    hd, wd = (-(-h // 2), -(-w // 2)) if scale == 0.5 else (h, w)
    masks, boxes, labels = [], [], []
    for c, p in polys:
        # rasterized like the evaluation's ground truth (pycocotools), at half the coordinates: OpenCV's fillPoly also
        # fills the outline pixels and would make every mask about half a pixel too large
        q = np.clip(p * scale, [0, 0], [wd, hd]).astype(np.float64)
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
    """Whole training photos with augmentation and instance targets: zoom +-20 % (the whole photo is
    resampled, nothing is cut), horizontal and vertical flips, 90 degree turns, brightness and contrast +-10 %.
    Index = epoch * 1,000,000 + position, so the augmentation of a photo depends on (seed, epoch, photo) only and not
    on the worker that loads it. H&E photos are listed twice per epoch."""

    def __init__(self, cfg, seed=0, zoom=(0.8, 1.2), jitter=0.1, limit=None, he_twice=True, augment=True, variant="raw", dec_scale=0.5, split="train"):
        """dec_scale: the decoder grid of the targets as a factor of the photo (0.5 = 1.0 µm/px, 1.0 = 0.5 µm/px).
        split: "train", or "train+val" = all photos of both splits (then nothing is held out: train.py --train-all)."""
        self.base = WholeImages(cfg, split, limit=limit, variant=variant)
        self.dec_scale = dec_scale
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
        return dict(uid=it["uid"], domain=it["domain"], image=torch.from_numpy(img).permute(2, 0, 1), target=instance_targets(polys, h, w, self.dec_scale))


def passthrough(batch):
    return batch[0]


def loader(ds, workers=8, shuffle=False, generator=None):
    """One whole image per step (sizes differ)."""
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=shuffle, num_workers=workers, collate_fn=passthrough,
                                       generator=generator, persistent_workers=False)
