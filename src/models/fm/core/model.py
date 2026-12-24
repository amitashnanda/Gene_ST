"""Instance model: encoder tokens + RGB stem -> feature pyramid (the adapter) -> instance head.

    model = InstanceModel(cfg, encoder="hibou_l", tile=448, head="maskrcnn")
    loss, parts = model(img, target)     # training: img 3 x H x W uint8 or float in [0, 1] (0.5 µm/px, whole photo)
    dets = model.predict(img)            # inference: instance masks in the 0.5 µm/px frame of the photo

Two pixel grids:
* the ENCODER grid: the photo at 0.5 µm/px (`um_enc`; 1.0 is possible), cut into tiles only to compute tokens (stitch.py);
* the DECODER grid: the photo at 1.0 µm/px (2 x 2 averaging). The pyramid has strides 4, 8, 16, 32 on this grid; boxes
  and masks are predicted on it and resampled once, at the end, into the 0.5 µm/px frame of the ground truth.
The instance head sees the pyramid of the WHOLE photo: no object is cut by the method.

Heads: 'maskrcnn' (torchvision Mask R-CNN on the pyramid; RPN, box and mask heads trained from scratch, with group
normalization) and 'mask2former' (Hugging Face Mask2Former; pixel decoder and transformer decoder initialized from the
COCO-instance weights, the Swin backbone of that checkpoint discarded).

Controls WITHOUT a foundation model (`control=`), same photos, same decoder grid, same training and inference code:
  'r50'               torchvision Mask R-CNN ResNet-50-FPN v2, COCO weights;
  'swin_t', 'swin_l'  Hugging Face Mask2Former with its own Swin backbone, COCO-instance weights.

Fine-tuning the encoder (`lora=dict(rank, alpha, dropout)`, plan, 3.1): the pretrained encoder weights
stay frozen; LoRA matrices in the query and value projections of every block are trained together with the adapter and
the head. In training the tokens then carry gradients back into the encoder, a few tiles at a time (stitch.py).
"""
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoders import Encoder, local_snapshot
from stitch import Stitcher
from vit_adapter import VitAdapterRead

NUM_CLASSES = 2                                   # Crypt (category 1), Gland (category 2)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
BACKBONE_PREFIXES = ("head.rcnn.backbone.body.", "head.backbone.", "enc.")
BOX_NMS = 0.7        # box IoU above which the lower-scored box of a class is dropped (Mask R-CNN). 0.7 as in Ultralytics'
#                      own validation, not torchvision's 0.5: the boxes of neighbouring oblique crypts overlap strongly.
#                      (Our YOLO scoring path, src/models/yolo/predict.py, uses Ultralytics' prediction default 0.5.)


def resample_tokens(tok, token_stride, cell_stride, size):
    """Token map -> map on another grid, by position (both strides in the same pixel unit).
    tok: 1 x C x hp x wp, cell (r, c) covering pixels [c * token_stride, (c + 1) * token_stride).
    -> 1 x C x h x w (float32): bilinear sample of the token map at the centres of cells of `cell_stride` pixels
    (edge tokens are repeated outside the token map). Coarser grids are averaged first, so nothing aliases.
    Always computed in float32: in bfloat16 (8 significant bits) the sampling positions of a large photo would be
    off by up to a whole token."""
    h, w = size
    tok = tok.float()
    r = cell_stride / token_stride
    if r >= 2:
        k = int(r)
        tok = F.avg_pool2d(tok, k, ceil_mode=True, count_include_pad=False)
        token_stride = token_stride * k
    hp, wp = tok.shape[-2:]
    ys = (torch.arange(h, device=tok.device, dtype=torch.float32) + 0.5) * cell_stride / token_stride / hp * 2 - 1
    xs = (torch.arange(w, device=tok.device, dtype=torch.float32) + 0.5) * cell_stride / token_stride / wp * 2 - 1
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    with torch.autocast(tok.device.type, enabled=False):
        return F.grid_sample(tok, torch.stack((gx, gy), -1)[None], mode="bilinear", padding_mode="border", align_corners=False)


def group_norm(c):
    return nn.GroupNorm(32 if c % 32 == 0 else 16, c)


def conv_gn(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), group_norm(cout), nn.GELU())


class Stem(nn.Module):
    """Small convolutional stem on the decoder image: fine boundaries, no tiles, no seams (strides 4, 8, 16, 32)."""

    def __init__(self, chans=(96, 192, 384, 384)):
        super().__init__()
        self.c2 = nn.Sequential(conv_gn(3, 48, 2), conv_gn(48, chans[0], 2), conv_gn(chans[0], chans[0]))
        self.c3 = nn.Sequential(conv_gn(chans[0], chans[1], 2), conv_gn(chans[1], chans[1]))
        self.c4 = nn.Sequential(conv_gn(chans[1], chans[2], 2), conv_gn(chans[2], chans[2]))
        self.c5 = nn.Sequential(conv_gn(chans[2], chans[3], 2), conv_gn(chans[3], chans[3]))
        self.chans = chans

    def forward(self, x):
        c2 = self.c2(x)
        c3 = self.c3(c2)
        c4 = self.c4(c3)
        return [c2, c3, c4, self.c5(c4)]


class Adapter(nn.Module):
    """ViT tokens (one map per chosen depth) + stem features -> pyramid P2..P5 with `ch` channels each.
    Level i takes the tokens of depth i (shallow -> fine level, deep -> coarse level) when 4 depths are given, else the
    one available map. Tokens are placed by position (resample_tokens), added to the stem feature of the level, mixed
    top-down (as in a feature pyramid network) and smoothed.
    Two encoder scales (coarse_stride given): the tokens of the second, coarser pass (same depths) get their own
    projections and are placed on the same pyramid cells. A separate projection per scale followed by a sum is the same
    linear map as concatenating the two token vectors of a cell and projecting once."""

    def __init__(self, enc_dim, n_token_maps, token_stride, ch=256, strides=(4, 8, 16, 32), use_tokens=True, use_stem=True, coarse_stride=None):
        super().__init__()
        self.strides, self.token_stride, self.n_maps, self.ch = strides, token_stride, n_token_maps, ch
        self.coarse_stride = coarse_stride
        self.use_tokens, self.use_stem = use_tokens, use_stem
        if not (use_tokens or use_stem):
            raise ValueError("the adapter needs the tokens, the stem, or both")
        self.stem = Stem() if use_stem else None
        self.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in Stem().chans]) if use_stem else None
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(enc_dim, ch, 1), group_norm(ch)) for _ in strides]) if use_tokens else None
        self.proj2 = (nn.ModuleList([nn.Sequential(nn.Conv2d(enc_dim, ch, 1), group_norm(ch)) for _ in strides])
                      if use_tokens and coarse_stride else None)
        self.smooth = nn.ModuleList([conv_gn(ch, ch) for _ in strides])

    def forward(self, tokens, dimg, tokens2=None):
        """tokens: list of 1 x C x hp x wp; dimg: 1 x 3 x Hd x Wd in [0, 1] (Hd, Wd multiples of 32); tokens2: the same
        depths from the coarse pass, or None. token_stride / coarse_stride are in decoder pixels (7 for a patch of 14 px
        at 0.5 µm/px, 14 at 1.0 µm/px, on the 1.0 µm/px decoder grid)."""
        if (tokens2 is None) != (self.proj2 is None):
            raise ValueError("the adapter was built for " + ("two token scales" if self.proj2 is not None else "one token scale"))
        hd, wd = dimg.shape[-2:]
        feats = self.stem((dimg - 0.5) / 0.25) if self.use_stem else [None] * len(self.strides)
        outs = []
        for i, s in enumerate(self.strides):
            o = self.lat[i](feats[i]) if self.use_stem else None
            if self.use_tokens:
                t = tokens[i] if self.n_maps == len(self.strides) else tokens[min(i, self.n_maps - 1)]
                p = self.proj[i](t.to(self.proj[i][0].weight.dtype if o is None else o.dtype))
                p = resample_tokens(p, self.token_stride, s, (hd // s, wd // s))
                if tokens2 is not None:
                    t2 = tokens2[i] if self.n_maps == len(self.strides) else tokens2[min(i, self.n_maps - 1)]
                    p = p + resample_tokens(self.proj2[i](t2.to(self.proj2[i][0].weight.dtype if o is None else o.dtype)), self.coarse_stride, s, (hd // s, wd // s))
                o = p if o is None else o + p
            outs.append(o)
        for i in range(len(outs) - 1, 0, -1):
            outs[i - 1] = outs[i - 1] + F.interpolate(outs[i], size=outs[i - 1].shape[-2:], mode="nearest")
        return [s(o) for s, o in zip(self.smooth, outs)]


class _Shim(nn.Module):
    """Stands in for a backbone inside a detection library: returns the pyramid computed beforehand."""

    def __init__(self, out_channels=256):
        super().__init__()
        self.out_channels = out_channels
        self.feats = None

    def forward(self, x):
        return self.feats


class _PlainTransform(nn.Module):
    """Takes the place of torchvision's GeneralizedRCNNTransform: optional input normalization and NO resizing, in
    training and at inference. (torchvision's own `_skip_resize` only holds in training mode; at inference it would
    shrink every photo to `min_size`.)"""

    def __init__(self, mean=None, std=None):
        super().__init__()
        self.normalize = mean is not None
        if self.normalize:
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def forward(self, images, targets=None):
        from torchvision.models.detection.image_list import ImageList
        x = torch.stack(list(images))
        if self.normalize:
            x = (x - self.mean) / self.std
        return ImageList(x, [(int(i.shape[-2]), int(i.shape[-1])) for i in images]), targets

    def postprocess(self, result, image_shapes, original_image_sizes):
        """Nothing is rescaled; the masks stay as the head made them (M x M per box) and are pasted by
        InstanceModel.finish directly into the 0.5 µm/px frame."""
        for size, orig in zip(image_shapes, original_image_sizes):
            if tuple(size) != tuple(orig):
                raise RuntimeError(f"the image size changed inside the detector: {tuple(orig)} -> {tuple(size)}")
        return result


class MaskRCNNHead(nn.Module):
    """torchvision Mask R-CNN on a given pyramid. Decoder pixels are 1 µm: anchors of 32-512 px at five aspect ratios
    cover the objects (glands from about 30 µm, crypts up to 900 µm). No internal resizing or normalization."""

    def __init__(self, ch=256, max_det=300, mask_size=28):
        super().__init__()
        from torchvision.models.detection import MaskRCNN
        from torchvision.models.detection.anchor_utils import AnchorGenerator
        from torchvision.models.detection.faster_rcnn import FastRCNNConvFCHead
        from torchvision.models.detection.mask_rcnn import MaskRCNNHeads
        from torchvision.models.detection.rpn import RPNHead
        from torchvision.ops import MultiScaleRoIAlign
        self.shim = _Shim(ch)
        anchors = AnchorGenerator(sizes=((32,), (64,), (128,), (256,), (512,)), aspect_ratios=((0.33, 0.5, 1.0, 2.0, 3.0),) * 5)
        self.rcnn = MaskRCNN(self.shim, num_classes=NUM_CLASSES + 1, min_size=32, max_size=100000, image_mean=[0.0, 0.0, 0.0],
                             image_std=[1.0, 1.0, 1.0], rpn_anchor_generator=anchors,
                             rpn_head=RPNHead(ch, anchors.num_anchors_per_location()[0], conv_depth=2),
                             box_head=FastRCNNConvFCHead((ch, 7, 7), [256, 256, 256, 256], [1024], norm_layer=group_norm),
                             mask_head=MaskRCNNHeads(ch, [256, 256, 256, 256], 1, norm_layer=group_norm),
                             mask_roi_pool=MultiScaleRoIAlign(featmap_names=["0", "1", "2", "3"], output_size=mask_size // 2, sampling_ratio=2),
                             box_detections_per_img=max_det, box_score_thresh=0.001, box_nms_thresh=BOX_NMS,
                             rpn_pre_nms_top_n_train=2000, rpn_post_nms_top_n_train=1000, rpn_pre_nms_top_n_test=2000,
                             rpn_post_nms_top_n_test=1000, box_batch_size_per_image=512)
        self.rcnn.transform = _PlainTransform()

    def limits(self, max_det, min_score):
        self.rcnn.roi_heads.detections_per_img, self.rcnn.roi_heads.score_thresh = max_det, min_score

    def forward(self, feats, dimg, target=None):
        if feats is not None:
            self.shim.feats = OrderedDict([(str(i), f) for i, f in enumerate(feats)] + [("pool", F.max_pool2d(feats[-1], 1, 2, 0))])
        if target is not None:
            t = {"boxes": target["boxes"], "labels": target["labels"] + 1, "masks": target["masks"]}
            ld = self.rcnn([dimg[0]], [t])
            return sum(ld.values()), {k.replace("loss_", ""): float(v) for k, v in ld.items()}
        out = self.rcnn([dimg[0]])[0]                     # boxes in decoder pixels; masks N x 1 x M x M probabilities inside the box
        return {"scores": out["scores"], "labels": out["labels"] - 1, "boxes": out["boxes"], "masks": out["masks"][:, 0]}


class MaskRCNNControl(MaskRCNNHead):
    """Control without a foundation model: torchvision Mask R-CNN ResNet-50-FPN v2 with its COCO weights,
    class layers replaced. Batch-normalization layers keep their COCO statistics (one photo per step)."""

    def __init__(self, cfg, max_det=300):
        nn.Module.__init__(self)
        from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
        from common import sha256
        w = cfg["local_weights"]["maskrcnn_r50_v2"]
        f = Path(w["file"])
        if not f.is_file() or sha256(f) != w["sha256"]:
            raise FileNotFoundError(f"{f}: COCO weights of the Mask R-CNN control are missing or differ from the recorded sha256")
        os.environ["TORCH_HOME"] = str(f.parents[2])                     # .../torch/hub/checkpoints/<file>: use the cached file
        m = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1, box_detections_per_img=max_det, box_score_thresh=0.001,
                                     box_nms_thresh=BOX_NMS)
        m.transform = _PlainTransform(IMAGENET_MEAN, IMAGENET_STD)
        m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, NUM_CLASSES + 1)
        m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, NUM_CLASSES + 1)
        self.rcnn = m

    def train(self, mode=True):
        super().train(mode)
        for mod in self.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()
        return self


class Mask2FormerHead(nn.Module):
    """Hugging Face Mask2Former (instance mode, classes Crypt and Gland) on a given pyramid, or (keep_backbone=True,
    the control) with the checkpoint's own Swin backbone on the decoder image."""

    def __init__(self, cfg, ch=256, max_det=300, init="mask2former_swin_l", queries=200, keep_backbone=False):
        super().__init__()
        from transformers import Mask2FormerForUniversalSegmentation
        local = local_snapshot(cfg, cfg["head_weights"][init])
        names = ["Crypt", "Gland"]
        m = Mask2FormerForUniversalSegmentation.from_pretrained(local, num_labels=NUM_CLASSES, id2label=dict(enumerate(names)),
                                                                label2id={c: i for i, c in enumerate(names)}, ignore_mismatched_sizes=True)
        self.keep_backbone = keep_backbone
        chans = list(m.model.pixel_level_module.encoder.channels)
        if keep_backbone:                                                 # control: the checkpoint's own Swin backbone, run by us
            self.backbone, self.to_head = m.model.pixel_level_module.encoder, None
            self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        else:                                                             # the checkpoint's Swin backbone is not used
            self.backbone, self.to_head = None, nn.ModuleList([nn.Conv2d(ch, c, 1) for c in chans])
        m.model.pixel_level_module.encoder = _Shim()                      # the decoders get the feature maps we hand them
        tm = m.model.transformer_module
        for name in ("queries_embedder", "queries_features"):            # more or fewer object queries than the checkpoint
            old = getattr(tm, name).weight.detach()
            if old.shape[0] != queries:
                g = torch.Generator().manual_seed(0)
                idx = torch.arange(queries) % old.shape[0]
                w = old[idx] + (0.01 * old.std() * torch.randn(queries, old.shape[1], generator=g)) * (torch.arange(queries) >= old.shape[0])[:, None]
                new = nn.Embedding(queries, old.shape[1])
                with torch.no_grad():
                    new.weight.copy_(w)
                setattr(tm, name, new)
        m.config.num_queries = queries
        self.m2f, self.max_det = m, max_det

    def limits(self, max_det, min_score):
        self.max_det = max_det

    def _run(self, feats, dimg, aux=False):
        """The backbone (control) runs in mixed precision; the pixel decoder and the transformer decoder in float32:
        their position embeddings and sampling positions lose up to a whole cell in bfloat16 on a large photo."""
        if self.keep_backbone:
            with torch.autocast(dimg.device.type, dtype=torch.bfloat16, enabled=dimg.is_cuda):
                maps = self.backbone((dimg - self.mean) / self.std).feature_maps
        with torch.autocast(dimg.device.type, enabled=False):
            maps = [f.float() for f in maps] if self.keep_backbone else [c(f.float()) for c, f in zip(self.to_head, feats)]
            self.m2f.model.pixel_level_module.encoder.feats = SimpleNamespace(feature_maps=maps)
            pm = torch.ones((1, dimg.shape[2], dimg.shape[3]), dtype=torch.long, device=dimg.device)
            return self.m2f(pixel_values=dimg.float(), pixel_mask=pm, output_auxiliary_logits=aux)   # aux: predictions of every decoder layer

    def forward(self, feats, dimg, target=None):
        out = self._run(feats, dimg, aux=target is not None)
        if target is not None:
            if not out.auxiliary_logits:
                raise RuntimeError("Mask2Former returned no auxiliary predictions: the deep supervision would be lost")
            with torch.autocast(dimg.device.type, enabled=False):          # Hungarian matching and the losses in full precision
                aux = [{k: v.float() for k, v in a.items()} for a in out.auxiliary_logits]
                ld = self.m2f.get_loss_dict(masks_queries_logits=out.masks_queries_logits.float(), class_queries_logits=out.class_queries_logits.float(),
                                            mask_labels=[target["masks"].float()], class_labels=[target["labels"].long()], auxiliary_predictions=aux)
                total = self.m2f.get_loss(ld)
            return total, {k.replace("loss_", ""): float(v) for k, v in ld.items() if k in ("loss_cross_entropy", "loss_mask", "loss_dice")}
        probs = out.class_queries_logits.float().softmax(-1)[0, :, :-1]                     # Q x K (no-object dropped)
        logits = out.masks_queries_logits.float()[0]                                        # Q x h x w (stride 4 of the decoder grid)
        sc, idx = probs.flatten().topk(min(self.max_det, probs.numel()))
        q, lab = idx // NUM_CLASSES, idx % NUM_CLASSES
        return {"scores": sc, "labels": lab, "mask_logits": logits[q]}                     # scores still to be multiplied by mask quality


class InstanceModel(nn.Module):
    def __init__(self, cfg, encoder="hibou_l", tile=448, head="maskrcnn", layers=None, um_enc=0.5, tile_batch=None, max_det=300,
                 use_tokens=True, use_stem=True, m2f_init="mask2former_swin_l", control=None, overlap_eval=0.5, mask_size=28, um_coarse=None,
                 lora=None, enc_chunk=16, um_dec=1.0, unfreeze_from=None, adapter="light"):
        """um_coarse: None = one encoder scale (um_enc). 1.0 (with um_enc 0.5) = two encoder scales: the photo is also
        encoded at 1.0 µm/px with the same tile size, so a tile sees twice the field of view.
        um_dec: pixel size of the DECODER grid, on which the adapter builds the pyramid and the head predicts: 1.0 µm/px
        (the default: 2 x 2 mean of the photo, mask cells of 4 µm) or 0.5 µm/px (the photo itself: mask cells of 2 µm and
        four times the cells; Mask2Former head only).
        lora: None = frozen encoder. dict(rank, alpha, dropout) = LoRA in every block of the encoder (encoders.py);
        unfreeze_from: None = frozen encoder. k = the weights of encoder blocks k .. depth are trained (1 = every block;
        encoders.Encoder.unfreeze); not together with LoRA;
        enc_chunk: tiles per checkpointed encoder segment in training (stitch.py; memory against speed);
        adapter: 'light' = the adapter above (tokens of one depth per pyramid level, added to a small convolution stem);
        'vit' = the ViT-Adapter-style adapter in its reading form (vit_adapter.py): a convolution branch that reads the
        token maps of every depth and of both encoder scales with deformable attention."""
        super().__init__()
        self.control, self.max_det, self.overlap_eval, self.template = control, max_det, overlap_eval, None
        self.um_enc = float(um_enc)
        self.um_coarse = float(um_coarse) if um_coarse else None
        self.um_dec = float(um_dec or 1.0)
        if self.um_dec not in (1.0, 0.5):
            raise ValueError("the decoder grid is 1.0 or 0.5 µm/px")
        if self.um_dec != 1.0 and (control or head != "mask2former" or float(um_enc) != 0.5):
            raise ValueError("a 0.5 µm/px decoder grid needs the Mask2Former head on a foundation-model encoder at 0.5 µm/px "
                             "(the anchors of the Mask R-CNN head and the controls are set for the 1.0 µm/px grid)")
        self.grad_chunk = None                                    # tiles per encoder segment when the encoder has trained weights
        if control:
            if (lora and lora.get("rank")) or unfreeze_from:
                raise ValueError("LoRA and unfrozen blocks need a foundation-model encoder; a control has none")
            if control not in ("r50", "swin_t", "swin_l"):
                raise ValueError(f"unknown control {control}")
            self.enc = self.stitch = self.adapter = None
            self.layers = []
            self.head_name = "maskrcnn" if control == "r50" else "mask2former"
            self.head = (MaskRCNNControl(cfg, max_det) if control == "r50" else
                         Mask2FormerHead(cfg, max_det=max_det, init=f"mask2former_{control}", keep_backbone=True))
            return
        if um_enc not in (0.5, 1.0):
            raise ValueError("the encoder works at 0.5 or 1.0 µm/px; the decoder at 1.0 µm/px")
        if self.um_coarse and (self.um_enc != 0.5 or self.um_coarse != 1.0 or not tile or not use_tokens):
            raise ValueError("two encoder scales: um_enc 0.5 with um_coarse 1.0, on tiles, with tokens in use")
        e = cfg["encoders"][encoder]
        d = e["depth"]
        self.layers = list(layers or [d // 4, d // 2, 3 * d // 4, d])
        if ((lora and lora.get("rank")) or unfreeze_from) and not use_tokens:
            raise ValueError("the encoder is to be trained (LoRA or unfrozen blocks), but the tokens are switched off")
        self.enc = Encoder(cfg, encoder, layers=self.layers, lora=lora, unfreeze_from=unfreeze_from)
        if self.enc.lora or self.enc.tuned:
            if int(enc_chunk) < 1:
                raise ValueError("enc_chunk must be at least 1 tile")
            self.grad_chunk = int(enc_chunk)
        self.head_name = head
        self.stitch = Stitcher(self.enc, tile=tile or None, tile_batch=tile_batch or {224: 256, 448: 64, 896: 16}.get(tile, 4))
        ts, cs = e["patch"] * self.um_enc / self.um_dec, (e["patch"] * self.um_coarse / self.um_dec if self.um_coarse else None)   # token strides in decoder pixels
        if adapter == "light":
            self.adapter = Adapter(e["dim"], len(self.layers), ts, use_tokens=use_tokens, use_stem=use_stem, coarse_stride=cs)
        elif adapter == "vit":
            if not (use_tokens and use_stem):
                raise ValueError("the ViT-Adapter-style adapter always uses the tokens and its own convolution branch")
            self.adapter = VitAdapterRead(e["dim"], len(self.layers), ts, coarse_stride=cs)
        else:
            raise ValueError(f"unknown adapter {adapter!r}: light or vit")
        self.head = MaskRCNNHead(max_det=max_det, mask_size=mask_size) if head == "maskrcnn" else Mask2FormerHead(cfg, max_det=max_det, init=m2f_init)

    # ---- parameters -------------------------------------------------------------------------------------------------
    def param_groups(self, lr, weight_decay, backbone_mult=0.1, enc_lr=None, layer_decay=1.0):
        """AdamW groups: no weight decay on biases, normalization weights and embeddings. A pretrained backbone that is
        trained (the controls) gets lr x backbone_mult. The trained weights of the foundation-model encoder (LoRA, or
        unfrozen blocks) get enc_lr (lr x backbone_mult if not given).
        layer_decay d < 1: the encoder's trained weights get one group per block, block k at enc_lr x d ** (depth - k):
        the last block trains at enc_lr and every block below it d times slower than the one above (names
        encoder_b<k>). With d = 1 the order and names of the groups are as before (new, new_nodecay, backbone,
        backbone_nodecay, encoder, encoder_nodecay), so earlier runs resume with their stored optimizer."""
        groups = {}
        depth = self.enc.depth if self.enc is not None else 0
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            kind = 2 if n.startswith("enc.") else 1 if n.startswith(BACKBONE_PREFIXES) else 0
            nd = p.ndim <= 1 or any(k in n for k in ("queries_", "level_embed", "position_bias_table", "position_embeddings"))
            blk = (self.enc.block_of(n[len("enc."):]) or depth) if kind == 2 and layer_decay != 1.0 else 0
            groups.setdefault((kind, nd, blk), []).append(p)
        rate = (lr, lr * backbone_mult, lr * backbone_mult if enc_lr is None else enc_lr)
        return [dict(params=ps, lr=rate[kind] * (layer_decay ** (depth - blk) if blk else 1.0), weight_decay=0.0 if nd else weight_decay,
                     name=("new", "backbone", "encoder")[kind] + (f"_b{blk:02d}" if blk else "") + ("_nodecay" if nd else ""))
                for (kind, nd, blk), ps in sorted(groups.items(), key=lambda kv: kv[0])]

    def trainable_state(self):
        """State to checkpoint: every parameter that is trained (the frozen encoder weights are never saved; with LoRA
        the small trained matrices are, with unfrozen blocks the weights of those blocks)."""
        return {n: p.detach() for n, p in self.named_parameters() if p.requires_grad}

    def load_trainable(self, state, init=False):
        """Put a checkpoint's trained weights into the model. Every trained weight must be in `state` and every tensor
        of `state` must belong to the model.
        init=True (a second training stage that starts from another run's weights): `state` may lack the encoder's
        trained weights; they stay as built (LoRA: zero effect; unfrozen blocks: the pretrained weights). Everything
        else must still fit.
        LoRA matrices of another rank are taken as they are: a file with averaged weights holds the mean of several
        updates, which needs the sum of their ranks (average_checkpoints.py).
        -> names of the trained weights that `state` did not hold (only with init=True)."""
        own = dict(self.named_parameters())
        missing = [n for n, p in own.items() if p.requires_grad and n not in state]
        extra = [n for n in state if n not in own or not own[n].requires_grad]
        kept = [n for n in missing if init and n.startswith("enc.")]
        missing = [n for n in missing if n not in kept]
        if missing or extra:
            raise RuntimeError(f"checkpoint does not fit the model: missing {missing[:5]}, unexpected {extra[:5]}")
        with torch.no_grad():
            for n, v in state.items():
                p = own[n]
                if p.shape != v.shape:
                    leaf, same = n.rsplit(".", 1)[-1], {"lora_A": 1, "lora_B": 0}
                    if leaf not in same or p.ndim != v.ndim or p.shape[same[leaf]] != v.shape[same[leaf]]:
                        raise RuntimeError(f"checkpoint does not fit the model: {n} is {tuple(v.shape)}, the model has {tuple(p.shape)}")
                    p.data = v.to(device=p.device, dtype=p.dtype).clone()
                else:
                    p.copy_(v.to(p))
        return kept

    def train(self, mode=True):
        super().train(mode)
        if self.enc is not None:
            self.enc.eval()                                       # the pretrained encoder never leaves eval mode;
            self.enc.lora_dropout(mode)                           # only the dropout inside the LoRA updates follows training
        return self

    # ---- geometry ---------------------------------------------------------------------------------------------------
    @staticmethod
    def to_float(img):
        return img.float().div(255) if img.dtype == torch.uint8 else img.float()

    @staticmethod
    def half(img):
        """3 x H x W at 0.5 µm/px -> 1 x 3 x ceil(H / 2) x ceil(W / 2) at 1.0 µm/px (2 x 2 mean; an odd side repeats its last line)."""
        h, w = img.shape[-2:]
        return F.avg_pool2d(F.pad(img[None], (0, w % 2, 0, h % 2), mode="replicate"), 2)

    def grids(self, img):
        """img: 3 x H x W in [0, 1] at 0.5 µm/px -> (encoder image, decoder image 1 x 3 x Hd' x Wd' padded to 32, (Hd, Wd)).
        The decoder image is the photo at 1.0 µm/px or, with um_dec 0.5, the photo itself."""
        if self.um_dec == 0.5:
            eimg, dimg = img, img[None]
        else:
            dimg = self.half(img)                                        # 1.0 µm/px
            eimg = img if self.um_enc == 0.5 else dimg[0]
        hd, wd = dimg.shape[-2:]
        dpad = F.pad(dimg, (0, (-wd) % 32, 0, (-hd) % 32), mode="replicate")
        return eimg, dpad, (hd, wd)

    @torch.no_grad()
    def set_template(self, images, n_phases=2, generator=None):
        """Position debiasing: estimate the in-tile position template from training photos (3 x H x W, [0, 1] or uint8)."""
        if self.um_coarse:
            raise NotImplementedError("position debiasing is not implemented for two encoder scales")
        tmpl, n = self.stitch.position_template((self.grids(self.to_float(i))[0] for i in images), n_phases=n_phases, generator=generator)
        self.template = tmpl
        return n

    def encode(self, eimg, training, generator=None, overlap=None, phase=None):
        """Training: tiles without overlap at a random grid offset. Inference: `overlap` (default self.overlap_eval) and
        the grid offset `phase` (default none; (py, px) in tokens, for the tile-offset check).
        Nothing is recorded for gradients, except in training when the encoder has trained weights (LoRA): then the
        tokens carry gradients, computed `grad_chunk` tiles at a time (stitch.py)."""
        grad = self.grad_chunk if training else None
        if self.stitch.direct:
            toks = self.stitch.tokens(eimg, grad_chunk=grad)
        elif training:
            toks = self.stitch.tokens(eimg, overlap=0.0, phase="random", generator=generator, template=self.template, grad_chunk=grad)
        else:
            toks = self.stitch.tokens(eimg, overlap=self.overlap_eval if overlap is None else overlap, phase=phase, template=self.template)
        return [t[None] for t in toks]

    def features(self, eimg, dimg, size, training, generator=None, overlap=None, phase=None):
        """size: (Hd, Wd) of the decoder image before padding. Two scales: the unpadded decoder image (1.0 µm/px) is the
        input of the coarse encoder pass; its tile grid gets its own offset in training."""
        if self.control:
            return None
        tokens = self.encode(eimg, training, generator, overlap, phase)
        tokens2 = None
        if self.um_coarse:                         # the photo at 1.0 µm/px: the unpadded decoder image, or (um_dec 0.5) half the photo
            cimg = dimg[0, :, :size[0], :size[1]] if self.um_dec == 1.0 else self.half(eimg)[0]
            tokens2 = self.encode(cimg, training, generator, overlap, phase)
        with torch.autocast(dimg.device.type, dtype=torch.bfloat16, enabled=dimg.is_cuda):
            feats = self.adapter(tokens, dimg, tokens2)
        return [f.float() for f in feats]         # the heads work in float32 (see MaskRCNNHead, Mask2FormerHead._run)

    # ---- training and inference -------------------------------------------------------------------------------------
    def forward(self, img, target, generator=None):
        """Training step on one photo. target: {'masks': N x Hd x Wd uint8 (decoder grid), 'boxes': N x 4 (x1, y1, x2, y2,
        decoder pixels), 'labels': N (0 Crypt, 1 Gland)}. -> (total loss, {part: value})."""
        img = self.to_float(img)
        eimg, dimg, (hd, wd) = self.grids(img)
        feats = self.features(eimg, dimg, (hd, wd), True, generator)
        masks = F.pad(target["masks"], (0, dimg.shape[-1] - wd, 0, dimg.shape[-2] - hd))
        t = {"masks": masks, "boxes": target["boxes"], "labels": target["labels"]}
        return self.head(feats, dimg, t)      # Mask R-CNN: float32 throughout (anchors and boxes are pixel coordinates)

    @torch.no_grad()
    def predict_raw(self, img, min_score=0.001, max_det=None, overlap=None, phase=None):
        """The network part of a prediction (GPU) -> dict of numpy arrays for finish().
        overlap, phase: encoder-tile overlap and grid offset for this call (defaults: self.overlap_eval, no offset)."""
        img = self.to_float(img)
        self.head.limits(max_det or self.max_det, min_score)
        eimg, dimg, size = self.grids(img)
        feats = self.features(eimg, dimg, size, False, overlap=overlap, phase=phase)
        out = self.head(feats, dimg)
        raw = {"size": tuple(img.shape[-2:]), "scores": out["scores"].float().cpu().numpy(), "labels": out["labels"].cpu().numpy()}
        if "mask_logits" in out:
            raw["logits"] = out["mask_logits"].float().cpu().numpy()        # N x h x w, stride 4 of the (padded) decoder grid
            raw["up"] = 8 if self.um_dec == 1.0 else 4                      # photo pixels per logit cell
        else:
            raw["boxes"] = out["boxes"].float().cpu().numpy()               # N x 4 (x1, y1, x2, y2), decoder pixels
            raw["probs"] = out["masks"].float().cpu().numpy()               # N x M x M inside each box
        return raw

    @staticmethod
    def finish(raw, min_score=0.001):
        """The CPU part: masks into the 0.5 µm/px frame of the photo, in one resampling step.
        -> list of {'score', 'label' (0 Crypt, 1 Gland), 'mask' (bool, cropped to its box), 'x1', 'y1'}.
        Mask2Former: a logit cell (y, x) of stride 4 covers photo pixels [8y, 8y + 8) (raw['up'] = 8; 4 with a decoder grid
        at 0.5 µm/px); score = class probability x mean mask probability. Mask R-CNN: cell (i, j) of the M x M mask covers
        1 / M of its box in each direction."""
        h, w = raw["size"]
        dets = []
        for j in range(len(raw["scores"])):
            score = float(raw["scores"][j])
            if "logits" in raw:
                lg = raw["logits"][j]
                pos = lg > 0
                if not pos.any():
                    continue
                score *= float((1.0 / (1.0 + np.exp(-lg[pos].astype(np.float64)))).mean())
                if score < min_score:
                    continue
                ys, xs = np.flatnonzero(pos.any(1)), np.flatnonzero(pos.any(0))
                ya, yb, xa, xb = max(0, ys[0] - 1), min(lg.shape[0], ys[-1] + 2), max(0, xs[0] - 1), min(lg.shape[1], xs[-1] + 2)
                k = int(raw.get("up", 8))
                up = cv2.resize(np.ascontiguousarray(lg[ya:yb, xa:xb]), None, fx=k, fy=k, interpolation=cv2.INTER_LINEAR) > 0
                x0, y0 = k * int(xa), k * int(ya)
            else:
                if score < min_score:
                    continue
                x1, y1, x2, y2 = (float(v) * 2.0 for v in raw["boxes"][j])                  # decoder pixels -> photo pixels
                x0, y0 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
                xe, ye = min(w, int(np.ceil(x2))), min(h, int(np.ceil(y2)))
                if xe <= x0 or ye <= y0 or x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
                    continue
                p = raw["probs"][j]
                sx, sy = p.shape[1] / (x2 - x1), p.shape[0] / (y2 - y1)                     # mask cells per photo pixel
                A = np.float64([[sx, 0, (x0 + 0.5 - x1) * sx - 0.5], [0, sy, (y0 + 0.5 - y1) * sy - 0.5]])   # output pixel -> mask index
                up = cv2.warpAffine(p, A, (xe - x0, ye - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 0.5
            up = up[: max(0, h - y0), : max(0, w - x0)]
            if up.size == 0:
                continue
            ys, xs = np.flatnonzero(up.any(1)), np.flatnonzero(up.any(0))
            if len(ys) == 0:
                continue
            dets.append({"score": score, "label": int(raw["labels"][j]), "mask": up[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1],
                         "x1": int(x0) + int(xs[0]), "y1": int(y0) + int(ys[0])})       # plain ints: these go into JSON files
        return dets

    def predict(self, img, min_score=0.001, max_det=None, overlap=None, phase=None):
        """One photo -> instances in the 0.5 µm/px frame (see finish)."""
        return self.finish(self.predict_raw(img, min_score, max_det, overlap, phase), min_score)
