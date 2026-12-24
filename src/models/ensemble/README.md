# Ensembles, test-time augmentation and robustness

Ensembles combine the stored predictions of finished models: outlines and scores. No model is trained. The environment is `spatial`, and everything except new predictions runs on the CPU.

## Rule of the ensemble

For each class, the detections of all models are sorted by their score. Each one starts an object and takes from every other model the best detection that overlaps it by at least 0.6. The score of the object is the sum of the scores divided by the number of models. Its outline is the majority vote of the outlines, weighted by the scores.

- **plain:** uses the scores of the models as they are.
- **calibrated:** first maps the score of each model to the chance of being right. The maps are fitted on other patients only.

## Run

The members and the ensembles are listed in `configs/members.yaml`. Enter your own run folders there.

```bash
$PY src/models/ensemble/check_validity.py                                              # do the members fit together?
$PY src/models/ensemble/score_validation.py                                            # scores on the validation images
$PY src/models/ensemble/fuse_visium.py --run runs/ensemble/v3/<ensemble>               # ensemble on Visium patches
$PY src/models/ensemble/test_time_augmentation.py --predict                            # eight flips and rotations of every image
$PY src/models/ensemble/robustness.py                                                  # H&E images that are made to look like Visium images
```

For Visium patches, every member has to predict them first.

## Files

| File | What it does |
|---|---|
| `fuse.py` | the rule, calibration, matching, paired bootstrap |
| `score_validation.py`, `check_validity.py`, `fuse_visium.py` | see above |
| `test_time_augmentation.py`, `robustness.py` | see above |
| `views.py`, `predict_views.py`, `predict_views_yolo.py` | flips and rotations; prediction with one member |
| `tests/` | tests |
