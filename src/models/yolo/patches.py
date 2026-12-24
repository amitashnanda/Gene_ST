"""Memory-safe drop-in for Ultralytics 8.4.215 `SegTaskAlignedAssigner.pair_overlaps` (YOLO26-seg training loss).

Why: YOLO26-seg assigns training targets by mask quality. For every ground-truth object it decodes the masks of its
3 x topk best candidate anchors at prototype resolution (1/4 of the input) and measures mask IoU. The original code
then sums the boolean (images, anchors, pixels) mask tensor with `pm.sum(-1)`, which PyTorch materializes as int64
(8 bytes per pixel). On our whole-image canvases (prototype ~1240 x 930 px, ~1,300 selected anchors) that is one
11.8 GB allocation, and it ran all three GPUs of the first P1 GPU smoke test out of memory.

What: the identical computation, in sub-chunks of anchors (about 128 M mask pixels each), with mask areas and
intersections summed in 2,048-pixel blocks in float32. That is exact for 0/1 masks below 2^24 pixels, so the IoUs
equal the original's (`src/models/yolo/tests/test_patches.py` compares both on CPU and GPU).

How: importing this module replaces the method (`yolo.trainer` and `yolo.train` import it, so the multi-GPU workers
get it too). It refuses any other Ultralytics version: re-check the original code before raising PATCHED_FOR.
Ultralytics' installed files are not modified.
"""
import torch
from ultralytics import __version__ as ULTRALYTICS_VERSION
from ultralytics.utils import tal

PATCHED_FOR = "8.4.215"
ORIGINAL = tal.SegTaskAlignedAssigner.pair_overlaps
_BLOCK = 2048                   # pixels per partial sum (as the original's intersection blocks)
_PIXELS_PER_CHUNK = 1 << 27     # ~128 M mask pixels per sub-chunk (as the original's image chunks)


def _block_sum(x, n):
    """Sum of the last dim of x (0/1 values) in float32, block by block: never casts the whole tensor."""
    return sum(x[..., k:k + _BLOCK].sum(-1, dtype=torch.float) for k in range(0, n, _BLOCK))


def pair_overlaps(self, indices, gt_bboxes, pd_bboxes, scores, labels, pd_coef, mask_scale, proto, gt_masks):
    """Return (IoU + mask IoU) / 2 per pair; mask IoU only for each gt's 3 * topk best box-metric pairs, else 0."""
    b, g, a = indices
    iou = tal.TaskAlignedAssigner.pair_overlaps(self, indices, gt_bboxes, pd_bboxes)
    dense = iou.new_zeros(self.bs, self.n_max_boxes, pd_bboxes.shape[1])
    metric = scores[b, a, labels[b, g, 0].long()].pow(self.alpha) * iou.pow(self.beta) + self.eps
    dense.view(-1).scatter_(0, (b * self.n_max_boxes + g) * dense.shape[-1] + a, metric)
    top = dense.topk(min(3 * self.topk, dense.shape[-1]), dim=-1).indices
    sel = torch.zeros_like(dense, dtype=torch.bool).scatter_(-1, top, True)[indices].nonzero().squeeze(1)
    miou = torch.zeros_like(iou)
    if len(sel):  # decode each selected anchor's mask once, packed into per-image slots
        na, (mh, mw) = dense.shape[-1], proto.shape[-2:]
        npix = mh * mw
        key, inv = (b[sel] * na + a[sel]).unique(return_inverse=True)
        ub, ua = key // na, key % na
        n = torch.bincount(ub, minlength=self.bs)
        slot = torch.arange(len(key), device=key.device) - (n.cumsum(0) - n)[ub]
        order = n.argsort(descending=True)
        r, counts = order.argsort()[ub], n[order].tolist()
        coef = pd_coef.new_zeros(self.bs, counts[0], pd_coef.shape[-1])
        boxes = pd_bboxes.new_zeros(self.bs, counts[0], 4)
        row = (r * counts[0] + slot)[:, None]
        coef.view(-1, coef.shape[-1]).scatter_(0, row.expand(-1, coef.shape[-1]), pd_coef[ub, ua])
        boxes.view(-1, 4).scatter_(0, row.expand(-1, 4), pd_bboxes[ub, ua] * mask_scale[ub])
        dtype = torch.half if proto.device.type == "cuda" else torch.float
        ious = iou.new_zeros(self.bs, gt_masks.shape[1], counts[0])
        i = 0
        while i < self.bs and counts[i]:
            m = counts[i]
            s = slice(i, i + max(1, _PIXELS_PER_CHUNK // (m * npix)))
            o = order[s]
            ns = len(o)
            gm = gt_masks[o].flatten(2).to(dtype)                       # (S, G, pixels)
            garea = _block_sum(gm, npix)                                  # (S, G)
            pr = proto[o].flatten(2)
            step = max(1, _PIXELS_PER_CHUNK // (ns * npix))               # anchors per sub-chunk
            for j in range(0, m, step):
                jj = slice(j, min(m, j + step))
                pm = (coef[s, jj] @ pr) > 0                               # (S, A, pixels)
                pm = crop_mask_like(pm, boxes[s, jj], mh, mw)
                pmt = pm.to(dtype).transpose(1, 2)
                with tal.autocast(False):  # exact FP16 integer sums over <=2048-pixel blocks, as the original
                    inter = sum((gm[..., k:k + _BLOCK] @ pmt[:, k:k + _BLOCK]).float() for k in range(0, npix, _BLOCK))
                parea = _block_sum(pm, npix)                              # (S, A): no int64 copy of pm
                union = garea[..., None] + parea[:, None] - inter
                ious[s, :, jj] = inter / union.clamp(min=1)
                del pm, pmt, inter, union
            i = s.stop
        miou.scatter_(0, sel, ious[r[inv], g[sel], slot[inv]])
    return (iou + miou) / 2


def crop_mask_like(pm, boxes, mh, mw):
    """The original's crop: binarized masks cut to their (prototype-pixel) boxes."""
    return tal.crop_mask(pm.view(-1, mh, mw), boxes.reshape(-1, 4)).view(pm.shape)


def apply():
    if ULTRALYTICS_VERSION != PATCHED_FOR:
        raise RuntimeError(f"yolo.patches was written for ultralytics {PATCHED_FOR}, found {ULTRALYTICS_VERSION}: "
                           "compare SegTaskAlignedAssigner.pair_overlaps with src/models/yolo/patches.py before using it")
    tal.SegTaskAlignedAssigner.pair_overlaps = pair_overlaps


apply()
