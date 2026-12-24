#!/usr/bin/env python
"""Training on every photo (--train-all): the photo lists and the default behaviour. CPU, about a minute.
  /path/to/envs/spatial/bin/python src/models/fm/tests/test_train_all.py"""
import sys
from collections import Counter
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "core"), str(Path(__file__).resolve().parents[1])]
from common import load_config                                                # noqa: E402
from data import TrainPhotos, WholeImages                                     # noqa: E402

CFG = load_config()

for variant in ("raw", "reinhard_he_fix"):
    tr, va, both = WholeImages(CFG, "train", variant=variant), WholeImages(CFG, "val", variant=variant), WholeImages(CFG, "train+val", variant=variant)
    assert len(tr) == 1764 and len(va) == 245 and len(both) == 2009, (variant, len(tr), len(va), len(both))
    u = lambda w: [x[0]["extra"]["uid"] for x in w.items]
    assert len(set(u(both))) == 2009 and set(u(both)) == set(u(tr)) | set(u(va)) and not set(u(tr)) & set(u(va))
    assert u(both) == sorted(u(both)) and u(tr) == sorted(u(tr))
    d = Counter(x[0]["extra"]["domain"] for x in both.items)
    assert d["ihc"] == 1607 and d["he_colon"] == 194 and d["he_ileum"] == 208, d
    assert sum(len(x[1]) for x in both.items) == 28972 + 4987, sum(len(x[1]) for x in both.items)
    ds_default, ds_all = TrainPhotos(CFG, variant=variant), TrainPhotos(CFG, variant=variant, split="train+val")
    assert len(ds_default) == 1764 + 319 and len(ds_all) == 2009 + 402, (len(ds_default), len(ds_all))
    g1, g2 = ds_all.epoch_groups(3), ds_all.epoch_groups(3)
    assert g1 == g2 and sum(len(g) for g in g1) == len(ds_all) + (4 - len(ds_all) % 4) % 4, "same epoch, same photos"
    print(variant, "lists ok:", len(both), "photos,", sum(len(x[1]) for x in both.items), "objects;", len(ds_all), "photo slots per epoch")

# a few real items of both splits: pixels, outlines and targets are there (one photo per split and domain)
ds = TrainPhotos(CFG, variant="reinhard_he_fix", split="train+val", augment=False)
want = {"train": 0, "val": 0}
by = {}
for k, (im, _) in enumerate(ds.base.items):
    by.setdefault(("val" if im["file_name"].startswith("images/val") else "train", im["extra"]["domain"]), k)
for (split, dom), k in by.items():
    it = ds.base[k]
    assert it["image"].ndim == 3 and it["image"].shape[0] == 3 and it["image"].shape[1:] == it["size05"], (split, dom)
    assert len(it["polys"]) == len(ds.base.items[k][1])
    out = ds[ds.order.index(k)] if k in ds.order else None
    assert out["target"]["labels"].shape[0] == len(it["polys"]) and out["image"].shape[0] == 3, (split, dom)
print("targets ok for", sorted(by))
assert {s for s, _ in by} == {"train", "val"}
print("ok  train-all: 2,009 photos, both splits readable, default behaviour unchanged")
