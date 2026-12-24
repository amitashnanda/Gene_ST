# Shared library

Code that all models use. It holds no model.

| Module | Content |
|---|---|
| `config.py`, `runs.py` | settings; run folders with status, log and checksums |
| `io.py`, `scale.py` | reading images; pixel size and resampling with exact outlines |
| `color.py`, `stain_aug.py` | tissue mask and colour normalization; stain augmentation |
| `split.py`, `coco.py`, `match.py` | groups and split; label files; search for near-duplicates |
| `evaluation.py`, `report.py` | scoring of every model; summary of a run |
| `photo/` | training, scoring and inference on whole images, shared by Mask R-CNN, Mask2Former and U-Net |
| `tests/` | tests |

## Scoring

Every model is scored by `evaluation.py` in the same way.

- **Images:** the validation images, whole, at 0.5 µm per pixel. They come from three domains: H&E ileum, H&E colon and IHC colon.
- **Prediction format:** a list of COCO results in `predictions_val.json`, with masks as run-length code at full resolution.
- **Average precision:** AP50:95, AP50 and AP75 of masks and boxes, for each class and domain, as `pycocotools` computes them.
- **Main measure:** mask AP50:95 of the class `Crypt` on H&E images, as the mean of ileum and colon.
- **Precision, recall and F1** at an overlap of 0.5. The score with the best F1 becomes the threshold for new images.
- **Confidence intervals:** 1,000 bootstrap samples of the images within each domain.
- **Comparison of two models:** a paired bootstrap, which draws the same images for both models. A second interval draws patients or slides instead of images where a domain has enough of them.

There is no separate labelled test set. The validation images are also used to choose `best.pt`.

## Weights files of a run

| File | Content |
|---|---|
| `avg_epoch<a>-<b>.pt` | mean of the weights saved from epoch 20 on; needs no choice of an epoch |
| `best.pt` | epoch with the best validation score |
| `last.pt` | last epoch |
| `epoch_<n>.pt` | weights saved every 10 epochs |

```bash
$PY -m genest.report --run runs/<model>/v3/<run>        # writes eval/summary.md with the scores of all files
```
