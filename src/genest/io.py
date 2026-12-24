"""Image I/O: read by content, composite alpha onto glass, write lossless PNG."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None          # Dataverse cores reach ~10,000 px
GLASS = (240, 240, 240)


def load_rgb(path):
    """RGB uint8. Pillow opens by content, so the 92 raw_unique '.png' files that hold JPEG data load fine.
    Alpha is composited onto glass (never black). ICC profiles and EXIF orientation are ignored on purpose,
    as the labelling tools did."""
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, GLASS)
            bg.paste(im, mask=im.getchannel("A"))
            return np.array(bg)
        return np.array(im.convert("RGB"))


def save_png(path, rgb, level=3):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, level]):
        raise IOError(f"could not write {path}")


def png_rgb(path):
    """Fast reader for our own derived PNGs (always 8-bit RGB)."""
    a = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if a is None:
        raise IOError(f"could not read {path}")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()
