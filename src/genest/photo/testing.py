"""Test pieces shared by the model folders' tests (src/models/<model>/tests/test_<model>.py): the same checks for every
whole-photo model, so that each folder's test file only adds what is its own.

  step_test(spec, device)             one real training step and one prediction with the model as the benchmark builds it
  ceiling_test(spec, form, ...)       the model's prediction format without a network: the annotations, brought into the
                                      form the model predicts, must come back in place through its finish() (the mask
                                      path), and their score is the ceiling of the format
"""
import traceback

import numpy as np
import torch

from genest import evaluation as ge

from .data import TrainPhotos, WholeImages, instance_targets
from .engine import _results, score_dets


def run(name, fn, results):
    try:
        results.append((name, True, fn() or ""))
    except Exception:  # noqa: BLE001
        results.append((name, False, traceback.format_exc().strip().split("\n")[-1][:300]))


def report(results):
    """Print PASS / FAIL lines -> exit code."""
    for name, ok, why in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {why}", flush=True)
    n_ok = sum(ok for _, ok, _ in results)
    print(f"{n_ok}/{len(results)} tests passed")
    return 0 if n_ok == len(results) else 1


def raster(p, h, w):
    """Outline -> mask with the evaluation's rasterizer (pycocotools)."""
    from pycocotools import mask as mu
    q = np.clip(np.asarray(p, np.float64), [0, 0], [w, h])
    return mu.decode(mu.frPyObjects([q.reshape(-1).tolist()], h, w))[..., 0] > 0


def step_test(spec, device, min_backbone_share=0.5):
    """One training step on a real photo of the model's image set, then one prediction: finite loss; gradients reach
    the new layers and the pretrained backbone; the optimizer groups hold every trained weight once, the backbone at
    lr x backbone_mult; a checkpoint of the trained weights fits back; predictions lie inside the photo, tightly cropped."""
    def go():
        cfg = spec.cfg
        torch.manual_seed(0)
        ds = TrainPhotos(cfg, seed=0, limit=40, variant=cfg["defaults"]["variant"])
        it = ds[ds.epoch_indices(0)[0]]
        img = it["image"].to(device)
        tgt = {k: v.to(device) for k, v in it["target"].items()}
        model = spec.build(cfg, None).to(device)
        model.train()
        total, parts = model(img, tgt)
        assert torch.isfinite(total), parts
        total.backward()
        named = dict(model.named_parameters())
        bb = [n for n in named if n.startswith(model.backbone_prefixes)]
        new = [n for n in named if not n.startswith(model.backbone_prefixes)]
        grad = lambda names: sum(float(named[n].grad.abs().sum()) for n in names if named[n].grad is not None)  # noqa: E731
        with_grad = sum(named[n].grad is not None and float(named[n].grad.abs().sum()) > 0 for n in bb) / max(1, len(bb))
        assert bb and new and grad(new) > 0 and grad(bb) > 0 and with_grad >= min_backbone_share, (len(bb), len(new), grad(new), grad(bb), with_grad)
        frozen = [n for n in bb if not named[n].requires_grad]
        groups = model.param_groups(1e-4, 0.05, 0.1)
        ids = [id(p) for g in groups for p in g["params"]]
        trained = [p for p in model.parameters() if p.requires_grad]
        assert len(ids) == len(set(ids)) == len(trained) and set(ids) == {id(p) for p in trained}       # every trained weight exactly once
        assert any(g["name"].startswith("backbone") and abs(g["lr"] - 1e-5) < 1e-12 for g in groups), [(g["name"], g["lr"]) for g in groups]
        assert any(g["name"].startswith("new") and abs(g["lr"] - 1e-4) < 1e-12 for g in groups)
        n_par = sum(p.numel() for p in trained) / 1e6
        n_bb = sum(named[n].numel() for n in bb if named[n].requires_grad) / 1e6
        state = {k: v.clone() for k, v in model.trainable_state().items()}
        model.load_trainable(state)                                  # a checkpoint of the trained part fits back
        model.eval()
        dets = model.predict(img, min_score=0.0)
        h, w = img.shape[-2:]
        for d in dets:
            mh, mw = d["mask"].shape
            assert d["x1"] >= 0 and d["y1"] >= 0 and d["x1"] + mw <= w and d["y1"] + mh <= h and d["label"] in (0, 1)
            assert d["mask"][0].any() and d["mask"][-1].any() and d["mask"][:, 0].any() and d["mask"][:, -1].any()   # tight crop
        return (f"{it['uid']} {h}x{w} px, {len(tgt['labels'])} objects, image set {cfg['defaults']['variant']}: loss {float(total):.3f} "
                f"({', '.join(f'{k} {v:.2f}' for k, v in parts.items())}); trained weights {n_par:.1f} M, of them backbone {n_bb:.1f} M at a tenth of the "
                f"learning rate ({len(frozen)} backbone tensors not trained); {len(dets)} predictions inside the frame")
    return go


def ceiling_test(spec, model_class, form, n_photos=40, floor_ap=0.80, floor_ap50=0.97):
    """form(target, h, w) -> the raw dict that model_class.finish() takes, made from the annotations of one photo
    (target = data.instance_targets on the working grid). Scored with the evaluator on `n_photos` validation photos."""
    def go():
        ds = WholeImages(spec.cfg, "val", limit=n_photos)
        gt = ge.load_gt(ds.gt_path)
        dets, ids, n_obj = [], [], 0
        for i in range(len(ds)):
            im, polys = ds.items[i]
            h, w = im["height"], im["width"]
            tg = instance_targets(polys, h, w)
            if not len(tg["labels"]):
                continue
            raw = form(tg, h, w)
            raw["size"] = (h, w)
            dets += _results(model_class, raw, im["id"], 0.001)
            ids.append(im["id"])
            n_obj += len(tg["labels"])
        m = score_dets(gt, dets, ids, nb=1)
        a = m["domains"]["all"]["classes"]
        ap = float(np.mean([a[c]["mask"]["AP"] for c in a]))
        ap50 = float(np.mean([a[c]["mask"]["AP50"] for c in a]))
        assert ap >= floor_ap and ap50 >= floor_ap50, (ap, ap50)
        return f"{len(ids)} validation photos, {n_obj} annotated objects -> {len(dets)} instances: mask AP50:95 {ap:.3f}, AP50 {ap50:.3f} (mean of the two classes)"
    return go
