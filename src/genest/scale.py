"""Physical scale: native µm/px, single-step resampling, exact polygon scaling.

Coordinates are continuous pixel coordinates (an image spans [0, W] x [0, H]), the COCO convention. OpenCV's
resize maps pixel centres the same way, so scaling a polygon is a plain multiply by the per-axis factors.
"""
import cv2
import numpy as np

INTERP = {"area": cv2.INTER_AREA, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def plan_resize(w, h, native_um, target_um=0.5, tol=0.03):
    """-> (w2, h2, sx, sy, method). Same factor in x and y; within `tol` of 1 the native pixels are kept."""
    f = native_um / target_um
    if abs(f - 1.0) <= tol:
        return w, h, 1.0, 1.0, "keep"
    w2, h2 = max(1, round(w * f)), max(1, round(h * f))
    return w2, h2, w2 / w, h2 / h, ("area" if f < 1 else "enlarge")


def resample(rgb, w2, h2, method, enlarge="cubic"):
    """One resampling step on uint8 (OpenCV rounds and saturates once)."""
    if method == "keep":
        return rgb
    interp = INTERP["area"] if method == "area" else INTERP[enlarge]
    return cv2.resize(rgb, (w2, h2), interpolation=interp)


def polygon_area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def scale_polygon(flat, sx, sy, w2, h2):
    """COCO flat polygon [x1, y1, ...] -> (N, 2) float array scaled and clipped to the new image."""
    p = np.asarray(flat, np.float64).reshape(-1, 2) * (sx, sy)
    p[:, 0] = p[:, 0].clip(0, w2)
    p[:, 1] = p[:, 1].clip(0, h2)
    return p


def bbox_xywh(p):
    x0, y0 = p.min(0)
    x1, y1 = p.max(0)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def estimate_um_per_px(polys_by_class, gland_um=107.0, crypt_um=97.0, min_glands=3):
    """Structure-size ruler: median gland equivalent diameter, else median crypt width
    (short side of the minimum-area rectangle). polys_by_class: {"Gland": [(N,2) arrays], "Crypt": [...]}."""
    glands, crypts = polys_by_class.get("Gland", []), polys_by_class.get("Crypt", [])
    if len(glands) >= min_glands or (glands and not crypts):
        d = float(np.median([np.sqrt(4 * polygon_area(p) / np.pi) for p in glands]))
        return gland_um / d, f"gland ruler, n={len(glands)}, median eq. diameter {d:.0f} px"
    if crypts:
        wid = float(np.median([min(cv2.minAreaRect(p.astype(np.float32))[1]) for p in crypts]))
        return crypt_um / wid, f"crypt-width ruler, n={len(crypts)}, median width {wid:.0f} px"
    return None, "no structures"
