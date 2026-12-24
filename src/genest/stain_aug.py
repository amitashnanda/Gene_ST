"""Stain augmentation: colour-only changes of a BGR uint8 image.

Geometry never changes, so labels never change; usable by every model's data pipeline.
Per image, each step with its own probability, in this order:
1. DAB -> H&E recolouring (IHC images only, p_dab_swap). The DAB (brown) amount is moved into haematoxylin
   (x U(dab_to_h)), and a light eosin tint proportional to the total stain amount is added (x U(eosin)).
   Brown CDX2 nuclei become purple and the tissue pinkish, so the model cannot rely on the brown colour that H&E
   (Visium) never has.
2. HED jitter (p_hed). Optical density -> haematoxylin / eosin / DAB amounts (Ruifrok-Johnston matrix, as
   skimage.color.rgb2hed); each amount x U(1 - hed_scale, 1 + hed_scale) + U(-hed_bias, hed_bias); back to colour
   (Tellez et al. 2018). Mostly multiplicative, so glass (optical density ~0) stays nearly white.
3. Greyscale (p_grey), 4. Gaussian blur with sigma U(blur_sigma) px (p_blur), 5. JPEG recompression at quality
   U(jpeg_q) (p_jpeg).
With no step applied the image is returned unchanged; the stain round trip alone is exact (to uint8 rounding).
Optical density per channel, relative to the IMAGE'S OWN WHITE:
  OD = -ln((I + 1) / (w + 1)), inverted exactly by I = (w + 1) exp(-OD) - 1,
  w = per-channel median of the brightest 2 % of pixels (the glass when there is any), each channel >= 150.
  Tinted glass of camera photos (greenish, dim) then has OD ~0 and keeps its own colour instead of being recoloured
  (with w = 255, as before, tinted glass counted as stain and turned purple under the DAB swap). white="fixed"
  restores the old reference (w = 255).
"""
import cv2
import numpy as np

RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],      # haematoxylin   (skimage.color.rgb_from_hed)
                         [0.07, 0.99, 0.11],      # eosin
                         [0.27, 0.57, 0.78]])     # DAB
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)


class StainAugment:
    def __init__(self, p_hed=0.8, hed_scale=0.1, hed_bias=0.01, p_dab_swap=0.5, dab_to_h=(0.8, 1.2),
                 eosin=(0.2, 0.6), p_grey=0.1, p_blur=0.2, blur_sigma=(0.3, 1.0), p_jpeg=0.3, jpeg_q=(60, 95),
                 white="image", white_top=0.02, white_min=150):
        self.p_hed, self.hed_scale, self.hed_bias = float(p_hed), float(hed_scale), float(hed_bias)
        self.p_dab_swap, self.dab_to_h, self.eosin = float(p_dab_swap), tuple(dab_to_h), tuple(eosin)
        self.p_grey, self.p_blur, self.blur_sigma = float(p_grey), float(p_blur), tuple(blur_sigma)
        self.p_jpeg, self.jpeg_q = float(p_jpeg), tuple(int(q) for q in jpeg_q)
        if white not in ("image", "fixed"):
            raise ValueError(f"white must be 'image' or 'fixed', not {white!r}")
        self.white, self.white_top, self.white_min = white, float(white_top), float(white_min)
        self.levels = np.arange(256, dtype=np.float64) + 1.0
        # images are BGR; cv2.transform computes dst = M @ src per pixel
        self.m_to_hed = np.ascontiguousarray(HED_FROM_RGB[::-1, :].T, dtype=np.float32)   # B,G,R OD -> H,E,D
        self.m_to_od = np.ascontiguousarray(RGB_FROM_HED[:, ::-1].T, dtype=np.float32)    # H,E,D -> B,G,R OD

    @classmethod
    def from_cfg(cls, cfg):
        return cls(**dict(cfg or {}))

    def white_of(self, img):
        """Per-channel white reference (B, G, R) of a BGR uint8 image: median of its brightest white_top pixels."""
        if self.white == "fixed":
            return np.full(3, 255.0)
        g = img.reshape(-1, 3).astype(np.int32).sum(1)
        k = max(1, int(round(g.size * self.white_top)))
        idx = np.argpartition(g, g.size - k)[g.size - k:]
        return np.maximum(np.median(img.reshape(-1, 3)[idx], 0).astype(np.float64), self.white_min)

    def to_hed(self, img, white=None):
        """BGR uint8 -> (h, w, 3) float32 stain amounts (H, E, D); OD relative to white (B, G, R; default 255)."""
        w = np.full(3, 255.0) if white is None else np.asarray(white, np.float64)
        lut = np.stack([-np.log(self.levels / (w[c] + 1.0)) for c in range(3)], 1).astype(np.float32).reshape(256, 1, 3)
        return cv2.transform(cv2.LUT(img, lut), self.m_to_hed)

    def from_hed(self, hed, white=None):
        """(h, w, 3) stain amounts -> BGR uint8, inverse of to_hed with the same white."""
        w = np.full(3, 255.0) if white is None else np.asarray(white, np.float64)
        od = cv2.transform(np.ascontiguousarray(hed, dtype=np.float32), self.m_to_od)
        out = cv2.exp(-od) * (w + 1.0).astype(np.float32).reshape(1, 1, 3) - 0.5        # (w + 1) exp(-OD) - 1, rounded
        return np.clip(out, 0, 255).astype(np.uint8)

    def __call__(self, img, ihc=False, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        swap = ihc and rng.random() < self.p_dab_swap
        jitter = rng.random() < self.p_hed
        if swap or jitter:
            white = self.white_of(img)
            hed = self.to_hed(img, white)
            if swap:
                total = hed.sum(2)
                hed[..., 0] += float(rng.uniform(*self.dab_to_h)) * hed[..., 2]
                hed[..., 1] += float(rng.uniform(*self.eosin)) * total
                hed[..., 2] = 0.0
            if jitter:
                a = rng.uniform(1 - self.hed_scale, 1 + self.hed_scale, 3).astype(np.float32)
                b = rng.uniform(-self.hed_bias, self.hed_bias, 3).astype(np.float32)
                hed = hed * a + b
            img = self.from_hed(hed, white)
        if rng.random() < self.p_grey:
            img = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if rng.random() < self.p_blur:
            img = cv2.GaussianBlur(img, (0, 0), float(rng.uniform(*self.blur_sigma)))
        if rng.random() < self.p_jpeg:
            q = int(rng.integers(self.jpeg_q[0], self.jpeg_q[1] + 1))
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        return img
