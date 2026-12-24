"""YOLO26-seg (env bench_yolo26). Training runs: runs/yolo/v3/; inference results: results/yolo/v3/;
pretrained weights: models/yolo/pretrained/.

configs/          experiments_v3.yaml: settings of P00 to P4 (common block + one entry per experiment; `base:` inherits, genest blocks merge)
scripts/          run.sh: start one experiment in the background:  bash src/models/yolo/scripts/run.sh P1 0 --epochs 30 --seed 1 --tag s1
train.py          what run.sh runs: run folder, provenance, Ultralytics training, then evaluate.py
data.py           P1-P4 data: whole images, no resize, size-grouped (or adaptive) batches padded with glass grey,
                  P4 stain augmentation through genest.stain_aug
trainer.py        GenestSegTrainer: Ultralytics SegmentationTrainer using data.py (importable: multi-GPU re-imports it)
patches.py        memory-safe replacement of YOLO26's mask-aware target assignment (identical results)
predict.py        whole-image prediction -> COCO-RLE instances in the 0.5 µm/px frame (P0 mapped from its own frame)
evaluate.py       predict the validation images of a run and score them (python -m yolo.evaluate --run <run>)
infer.py          a trained run on a folder of patches (e.g. Visium) -> results/yolo/v3/<name>_<stamp>/
tests/            unit tests: test_data.py, test_predict.py, test_patches.py
"""
