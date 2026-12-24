"""Whole-photo training shared by the benchmark models src/models/maskrcnn, src/models/mask2former and src/models/unet (protocol v3).

No model code lives here. A model folder holds its model (model.py), its settings (config.yaml), thin entry scripts
(train.py, evaluate.py, average_checkpoints.py), a launcher (run.sh) and its tests; this package holds what is the
same for every model, so that all of them are trained and scored by one protocol:

  common.py    a model folder's config.yaml (guard: runs/<model>/v3 and results/<model>/v3 only), logging, provenance
  data.py      whole photos of dataset/derived/v3 with their outlines; image set raw | reinhard_ihc; the whole-photo
               augmentation (zoom, flips, quarter turns, brightness / contrast); instance targets
  model.py     PhotoModel: the interface a model implements (loss, raw, finish) and what is shared (the 1.0 µm/px
               working image, optimizer groups, checkpoints)
  engine.py    weight averaging (EMA), prediction of whole photos, scoring with genest.evaluation, selection score
  train.py     the training run: one run on one or several GPUs, validation, early stopping, checkpoints, resume;
               when training ends: the averaged-weights file and the full scoring
  evaluate.py  scoring of a run's weights files on the validation photos -> <run>/eval/, eval/summary.md
  average.py   one weights file = the mean of a run's saved epoch files
  infer_patches.py   a trained run on a folder of image patches (e.g. Visium): the files of src/models/fm/infer_patches.py;
               a run trained on the IHC-normalized photos reads the colour-mapped copies of normalize_patches.py

The recipe is the one of the foundation-model runs (src/models/fm/train.py), so the benchmark models
and the foundation model differ in the model and its image set only: photos one by one at 1.0 µm/px (never cropped),
4 photos per optimizer step, AdamW, warm-up and polynomial decay, averaged weights for validation and saving,
selection by mask AP50:95 + box AP50:95 over all validation photos, scoring in the 0.5 µm/px frame of the ground truth.
"""
