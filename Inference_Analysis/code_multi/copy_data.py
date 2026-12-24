#!/usr/bin/env python
"""Step 0: the sample's Visium data, copied from dataset/visium/<section> (OLD in samples.py) into <sample>/data and checked by hash.

   IA_SAMPLE=<sample> PYTHONNOUSERSITE=1 /path/to/envs/spatial/bin/python code_multi/copy_data.py
-> <sample>/data/filtered_feature_bc_matrix.h5, <sample>/data/spatial/ (tissue_positions_list.csv, scalefactors_json.json, tissue_hires_image.png, tissue_lowres_image.png, ...)
The slide itself is read in place from dataset/inference_dataset (read only); checked here to be byte-identical to the slide image next to the counts."""
import hashlib
import shutil

from common import CFG, DATA, NAME, SLIDE


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    old = CFG["old"]
    if CFG.get("data"):
        raise SystemExit(f"{NAME} reads its data in place ({DATA}); nothing to copy")
    DATA.mkdir(parents=True, exist_ok=True)
    files = [old / "filtered_feature_bc_matrix.h5"] + sorted(p for p in (old / "spatial").iterdir() if p.is_file() and not p.name.startswith("."))   # not .ipynb_checkpoints
    for f in files:
        t = DATA / f.relative_to(old)
        t.parent.mkdir(parents=True, exist_ok=True)
        if not t.is_file() or md5(t) != md5(f):
            shutil.copy2(f, t)
        assert md5(t) == md5(f), t
        print(f"copied, same md5: {t.relative_to(DATA.parent)} ({t.stat().st_size / 1e6:.1f} MB)")
    olds = [p for p in old.glob("*.jpg") if p.stat().st_size == SLIDE.stat().st_size]
    same = [p for p in olds if md5(p) == md5(SLIDE)]
    print(f"slide {SLIDE} is byte-identical to the slide image next to the counts: {[p.name for p in same]}")
    assert same, "slide differs from the image next to the counts"


if __name__ == "__main__":
    main()
