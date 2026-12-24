"""Aspect-preserving resize onto a square canvas with glass padding, and the exact coordinate maps.

No cropping, no stretching, no µm/px resampling: the whole image is scaled by ONE factor so that its long side equals
the canvas side, centred, and the rest of the canvas is filled with the image's own glass colour.

Frames:  original pixels (x, y)  ->  canvas pixels (X, Y) = (x * sx + left, y * sy + top),
         sx = new_w / w and sy = new_h / h are the realized factors (equal up to rounding of the short side).
"""
import cv2
import numpy as np

INTERP = {"area": cv2.INTER_AREA, "lanczos": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}


def plan(w, h, size=1024, upscale=True, center=True):
    """Geometry of an image of w x h original pixels on a size x size canvas."""
    w, h = int(w), int(h)
    s = size / max(w, h)
    if not upscale:
        s = min(s, 1.0)
    new_w = min(size, max(1, int(round(w * s))))
    new_h = min(size, max(1, int(round(h * s))))
    left = (size - new_w) // 2 if center else 0
    top = (size - new_h) // 2 if center else 0
    return {"w": w, "h": h, "size": int(size), "scale": s, "new_w": new_w, "new_h": new_h, "left": left, "top": top,
            "sx": new_w / w, "sy": new_h / h}


def resize(img, p, shrink="area", enlarge="lanczos"):
    """Whole image -> (new_h, new_w). INTER_AREA when shrinking (anti-aliased), Lanczos when enlarging."""
    h, w = img.shape[:2]
    if (w, h) != (p["w"], p["h"]):
        raise ValueError(f"image is {w}x{h}, plan is for {p['w']}x{p['h']}")
    if (p["new_w"], p["new_h"]) == (w, h):
        return img
    interp = INTERP[shrink] if p["new_w"] * p["new_h"] < w * h else INTERP[enlarge]
    return cv2.resize(img, (p["new_w"], p["new_h"]), interpolation=interp)


def glass_color(img, top_fraction=0.02):
    """Glass colour of an image: per-channel median of its brightest pixels (top `top_fraction` by channel sum).
    On a slide that is the glass itself and the empty lumens; it needs no scale and no tissue model."""
    px = img.reshape(-1, 3)
    s = px.astype(np.uint16).sum(1)
    k = max(1, int(round(len(s) * top_fraction)))
    thr = np.partition(s, len(s) - k)[len(s) - k]
    return np.median(px[s >= thr], axis=0).round().astype(np.uint8)


def pad_color(resized, fallback, top_fraction=0.02, min_channel=170):
    """(colour, used_fallback): the image's glass colour, or `fallback` when its brightest pixels are too dark to be
    glass (an image that is all dense tissue)."""
    c = glass_color(resized, top_fraction)
    if int(c.min()) < min_channel:
        return np.asarray(fallback, dtype=np.uint8), True
    return c, False


def to_canvas(resized, p, color):
    """Place the resized image on the canvas; everything else gets `color` (same channel order as the image)."""
    if resized.shape[:2] != (p["new_h"], p["new_w"]):
        raise ValueError(f"resized image is {resized.shape[:2]}, plan says {(p['new_h'], p['new_w'])}")
    out = np.empty((p["size"], p["size"], 3), dtype=np.uint8)
    out[:] = np.asarray(color, dtype=np.uint8)
    out[p["top"]:p["top"] + p["new_h"], p["left"]:p["left"] + p["new_w"]] = resized
    return out


def image_region(p):
    """(x1, y1, x2, y2) of the image inside the canvas (x2, y2 exclusive)."""
    return p["left"], p["top"], p["left"] + p["new_w"], p["top"] + p["new_h"]


# ------------------------------------------------------------------------------------------------ coordinates
def norm_to_canvas_norm(xy, p):
    """Polygon normalized to the ORIGINAL image ([0, 1] x [0, 1], YOLO style) -> normalized to the canvas."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    out = np.empty_like(xy)
    out[:, 0] = (xy[:, 0] * p["new_w"] + p["left"]) / p["size"]
    out[:, 1] = (xy[:, 1] * p["new_h"] + p["top"]) / p["size"]
    return out


def canvas_to_original(xy, p):
    """Canvas pixels -> original pixels."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    out = np.empty_like(xy)
    out[:, 0] = (xy[:, 0] - p["left"]) / p["sx"]
    out[:, 1] = (xy[:, 1] - p["top"]) / p["sy"]
    return out


def original_to_canvas(xy, p):
    """Original pixels -> canvas pixels."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    out = np.empty_like(xy)
    out[:, 0] = xy[:, 0] * p["sx"] + p["left"]
    out[:, 1] = xy[:, 1] * p["sy"] + p["top"]
    return out


def mask_crop_to_frame(m, x1, y1, p, out_w, out_h):
    """A boolean mask crop whose top-left corner is at canvas pixel (x1, y1) -> the same mask in a frame of
    out_w x out_h pixels that shows the whole original image (the original itself, or any uniformly scaled copy such
    as the 0.5 µm/px ground-truth frame). Returns (mask, X1, Y1) in that frame, or None if nothing is left."""
    rx1, ry1, rx2, ry2 = image_region(p)
    h, w = m.shape
    cx1, cy1, cx2, cy2 = max(x1, rx1), max(y1, ry1), min(x1 + w, rx2), min(y1 + h, ry2)   # cut away the padding
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    m = m[cy1 - y1:cy2 - y1, cx1 - x1:cx2 - x1]
    fx, fy = out_w / p["new_w"], out_h / p["new_h"]
    X1, Y1 = int(round((cx1 - rx1) * fx)), int(round((cy1 - ry1) * fy))
    X2 = min(out_w, max(X1 + 1, int(round((cx2 - rx1) * fx))))
    Y2 = min(out_h, max(Y1 + 1, int(round((cy2 - ry1) * fy))))
    if X2 <= X1 or Y2 <= Y1:
        return None
    if (X2 - X1, Y2 - Y1) != (m.shape[1], m.shape[0]):
        m = cv2.resize(m.astype(np.float32), (X2 - X1, Y2 - Y1), interpolation=cv2.INTER_LINEAR) > 0.5
    if not m.any():
        return None
    return m, X1, Y1


# ------------------------------------------------------------------------------------------------ labels
def read_yolo_polygons(path):
    """[(class, (N, 2) array normalized to the image)] of a YOLO-seg label file."""
    out = []
    for ln in open(path).read().splitlines():
        t = ln.split()
        if len(t) >= 7 and len(t) % 2 == 1:
            out.append((int(t[0]), np.asarray(t[1:], dtype=np.float64).reshape(-1, 2)))
    return out


def yolo_line(cls, xy):
    xy = np.clip(np.asarray(xy, dtype=np.float64).reshape(-1, 2), 0.0, 1.0)
    return f"{int(cls)} " + " ".join(f"{v:.6f}" for v in xy.reshape(-1))


def polygon_area(xy):
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
