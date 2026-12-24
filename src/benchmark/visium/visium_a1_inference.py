#!/usr/bin/env python
"""Inference of EVERY trained model of protocol v3 on the Visium A1 patches: best, last and averaged weights,
three patch sets, one result folder each, and filled overlays. Uses each family's own inference script; this file only builds the
commands, renames the finished folders, draws the filled overlays (visium_filled_overlays.py) and keeps the table of jobs.

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/benchmark/visium/visium_a1_inference.py --list                     every job and where its result goes (nothing runs)
  $PY src/benchmark/visium/visium_a1_inference.py --run [--only TEXT] [--limit N]    run the jobs that are not finished (one GPU)
  $PY src/benchmark/visium/visium_a1_inference.py --report                   README.md, counts.csv and counts.md of the finished jobs

Models:
  yolo           YOLO26m-seg P00 (raw RGB), P01 (photos mapped to the IHC reference), P02 (mapped to the H&E target),
                 P04 (raw RGB with stain augmentation)
  dino_yolo_sam  YOLO26m-seg on canvases normalized to the IHC reference (whole-image Reinhard): DINOv3-distilled and COCO-initialised
                 arms of the run 'strict_r1' (without SAM)
  maskrcnn, mask2former, unet   Mask R-CNN R50-FPN, Mask2Former Swin-T, U-Net R50: raw RGB and / or photos mapped to the IHC reference
  fm             frozen Hibou-L (raw RGB; normalized per stain; all mapped to H&E), Hibou-L with LoRA, Hibou-L with all blocks fine-tuned,
                 frozen UNI, frozen UNI2-h
Patch sets (A1 only): small intestine old_patches_A1 and final_patches/A1; large intestine old_patches_A1.

Colour rule: a model trained on raw RGB reads the patches as they are; a model trained on normalized photos reads the copies
of the patches that were mapped the same way (src/preprocessing/visium/normalize_patches.py -> dataset/derived/v3/inference/reinhard_<x>/;
for the DINO arms src/models/dino_yolo_sam/prepare_patches.py). Pictures are always drawn over the ORIGINAL patches.

Pixel size: small intestine final patches 0.5 µm/px (from their _coordinates.json), old patches 0.1725 µm/px, large intestine
1.2 µm/px. Thresholds: the validated best-F1 thresholds of each
weights file (eval/<weights>/metrics.json).

Results: results/<family>/v3/<model>_<images>/<best|last|averaged>/<patch set>/ with the family's own files
(predictions.json, detections.csv, overlays/ with outlines, summary.md, run_config.yaml, run.log, versions.txt, STATUS),
overlays_filled/ (filled regions, the pictures to look at) and overview_filled.jpg. Index, counts and logs:
results/benchmark/v3/visium_A1_20261123/.
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables")]
SPY = "/path/to/envs/spatial/bin/python"
YPY = "/path/to/envs/bench_yolo26/bin/python"
TAG = "visium_A1_20261123"                       # name of this round of inference: its index, logs and counts
INDEX = ROOT / "results" / "benchmark" / "v3" / TAG
DATA = ROOT / "dataset" / "inference_dataset"
COPIES = ROOT / "dataset" / "derived" / "v3" / "inference"

SETS = {      # name: (folder below dataset/inference_dataset, µm per pixel for the scripts that need it, needs --um-per-px in photo/fm)
    "small_intestine_old_patches_A1": ("small_intestine/old_patches/old_patches_A1", 0.1725, True),
    "small_intestine_final_patches_A1": ("small_intestine/final_patches/A1", 0.5, False),
    "large_intestine_old_patches_A1": ("large_intestine/old_patches_A1", 1.2, True),          # named final_patches_A1
}

# one entry per trained run. root = results/<root>/v3; path = folder <model>_<images> in it;
# kind = how it is run;
# copies = the folder of normalized copies the model must see (None: raw patches); weights = label -> scored file name
RUNS = [
    dict(root="yolo", path="P00_raw_rgb", title="YOLO26m P00, raw RGB", kind="yolo", run="runs/yolo/v3/P00_s0_20261120_235620", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch21-91")),
    dict(root="yolo", path="P01_ihc_normalized", title="YOLO26m P01, IHC-normalized", kind="yolo", run="runs/yolo/v3/P01_s0_20261120_235625", copies="reinhard_ihc",
         weights=dict(best="best", last="last", averaged="avg_epoch21-91")),
    dict(root="yolo", path="P02_he_normalized", title="YOLO26m P02, H&E-normalized", kind="yolo", run="runs/yolo/v3/P02_s0_20261120_235630", copies="reinhard_he",
         weights=dict(best="best", last="last", averaged="avg_epoch21-91")),
    dict(root="yolo", path="P04_raw_rgb_stain_augmented", title="YOLO26m P04, raw RGB + stain augmentation", kind="yolo", run="runs/yolo/v3/P04_s0_20261120_235635", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch21-111")),
    dict(root="dino_yolo_sam", path="dino_distilled_ihc_normalized_old_reinhard", title="DINOv3-distilled YOLO26m, old Reinhard to IHC", kind="dino",
         run="runs/dino_yolo_sam/v3/train_dino_strict_r1_s0_20261122_044343", copies="old_reinhard",
         weights=dict(best="best", last="last", averaged="avg_epoch21-101")),
    dict(root="dino_yolo_sam", path="coco_init_ihc_normalized_old_reinhard", title="COCO-initialised YOLO26m, old Reinhard to IHC", kind="dino",
         run="runs/dino_yolo_sam/v3/train_coco_strict_r1_s0_20261122_053203", copies="old_reinhard",
         weights=dict(best="best", last="last", averaged="avg_epoch21-151")),
    dict(root="maskrcnn", path="r50fpn_raw_rgb", title="Mask R-CNN R50-FPN, raw RGB", kind="photo", module="maskrcnn", run="runs/maskrcnn/v3/r50fpn_raw_s0_20261123_014525",
         copies=None, weights=dict(best="best", last="last", averaged="avg_epoch020-100")),
    dict(root="maskrcnn", path="r50fpn_ihc_normalized", title="Mask R-CNN R50-FPN, IHC-normalized", kind="photo", module="maskrcnn",
         run="runs/maskrcnn/v3/r50fpn_reinhard_ihc_s0_20261121_213759", copies="reinhard_ihc", weights=dict(best="best", last="last", averaged="avg_epoch020-100")),
    dict(root="mask2former", path="swin_t_raw_rgb", title="Mask2Former Swin-T, raw RGB", kind="photo", module="mask2former", run="runs/mask2former/v3/swin_t_raw_s0_20261122_222155",
         copies=None, weights=dict(best="best", last="last", averaged="avg_epoch020-080")),
    dict(root="mask2former", path="swin_t_ihc_normalized", title="Mask2Former Swin-T, IHC-normalized", kind="photo", module="mask2former",
         run="runs/mask2former/v3/swin_t_reinhard_ihc_s0_20261122_000949", copies="reinhard_ihc", weights=dict(best="best", last="last", averaged="avg_epoch020-070")),
    dict(root="unet", path="r50_ihc_normalized", title="U-Net R50, IHC-normalized", kind="photo", module="unet", run="runs/unet/v3/r50_reinhard_ihc_s0_20261122_030807",
         copies="reinhard_ihc", weights=dict(best="best", last="last", averaged="avg_epoch020-090")),
    dict(root="fm", path="hibou_l_frozen_raw_rgb", title="Hibou-L frozen, raw RGB", kind="fm", run="runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_s0_20261121_011948", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch020-070")),
    dict(root="fm", path="hibou_l_frozen_per_stain_normalized", title="Hibou-L frozen, per-stain normalized", kind="fm", stain="he",
         run="runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_reinhard_stain_s0_20261122_125715", copies="reinhard_he (stain he)", weights=dict(best="best", last="last", averaged="avg_epoch020-070")),
    dict(root="fm", path="hibou_l_frozen_all_to_he_normalized", title="Hibou-L frozen, all mapped to H&E", kind="fm",
         run="runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_reinhard_he_fix_s0_20261122_130456", copies="reinhard_he", weights=dict(best="best", last="last", averaged="avg_epoch020-080")),
    dict(root="fm", path="hibou_l_lora16_raw_rgb", title="Hibou-L LoRA rank 16, raw RGB", kind="fm", run="runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_lora16_s0_20261121_234324", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch005-030")),
    dict(root="fm", path="hibou_l_finetuned_all_blocks_per_stain_normalized", title="Hibou-L all 24 blocks fine-tuned, per-stain normalized", kind="fm", stain="he",
         run="runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_ft1_reinhard_stain_s0_20261122_194806", copies="reinhard_he (stain he)",
         weights=dict(best="best", last="last", averaged="avg_epoch005-020")),
    dict(root="fm", path="uni_frozen_raw_rgb", title="UNI frozen, raw RGB", kind="fm", run="runs/fm/v3/uni/uni_t448_um0.5+1_mask2former_s0_20261122_235702", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch020-060")),
    dict(root="fm", path="uni2h_frozen_raw_rgb", title="UNI2-h frozen, raw RGB", kind="fm", run="runs/fm/v3/uni2_h/uni2_h_t448_um0.5+1_mask2former_s0_20261123_034829", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch020-080")),
]


def jobs():
    out = []
    for r in RUNS:
        for w, wf in r["weights"].items():
            for s, (folder, um, need) in SETS.items():
                final = ROOT / "results" / r["root"] / "v3" / r["path"] / w / s
                out.append(dict(r=r, w=w, wf=wf, s=s, folder=folder, um=um, need=need, final=final, slug=f"{r['root']}__{r['path'].replace('/', '__')}__{w}__{s}"))
    return out


def command(j):
    r, name = j["r"], f"{j['r']['path']}/{j['w']}/{j['s']}"
    raw = DATA / j["folder"]
    env = dict(os.environ, PYTHONNOUSERSITE="1", OMP_NUM_THREADS="4", CUDA_VISIBLE_DEVICES="0", PYTHONPATH="src:src/models")
    if r["kind"] == "yolo":
        inp = raw if not r["copies"] else COPIES / r["copies"] / j["folder"]
        cmd = ["bash", "-c", f"exec {YPY} -m yolo.infer --run {r['run']} --weights {j['wf']} --input {inp} --um-per-px {j['um']} --device 0 --name {name}"]
    elif r["kind"] == "dino":
        cmd = [YPY, "src/models/dino_yolo_sam/infer_patches.py", "--run", r["run"], "--weights", j["wf"], "--input", str(raw), "--um-per-px", str(j["um"]), "--device", "0", "--name", name]
    elif r["kind"] == "photo":
        cmd = [SPY, "-m", f"{r['module']}.infer_patches", "--run", r["run"], "--weights", j["wf"], "--input", str(raw), "--name", name, "--device", "0"]
        cmd += ["--um-per-px", str(j["um"])] if j["need"] else []
    else:
        cmd = [SPY, "src/models/fm/infer_patches.py", "--run", r["run"], "--weights", j["wf"], "--input", str(raw), "--name", name, "--device", "0"]
        cmd += ["--um-per-px", str(j["um"])] if j["need"] else []
        cmd += ["--stain", r["stain"]] if r.get("stain") else []
    return cmd, env


def status(d):
    f = d / "STATUS"
    return f.read_text().split()[0] if f.is_file() else None


def done(j):
    return j["final"].is_dir() and status(j["final"]) == "DONE" and (j["final"] / "overlays_filled").is_dir()


def count(final):
    """(patches, crypts, glands, merged crypts, merged glands, number of saved detections) of a finished result folder."""
    def n(f, cls):
        if not f.is_file():
            return None
        return sum(1 for r in csv.DictReader(open(f)) if r.get("class") == cls)
    d, m = final / "detections.csv", final / "detections_merged.csv"
    preds = json.loads((final / "predictions.json").read_text())
    return dict(patches=len({p["patch"] for p in preds}), crypts=n(d, "Crypt"), glands=n(d, "Gland"), merged_crypts=n(m, "Crypt"), merged_glands=n(m, "Gland"), detections_saved=len(preds))


FIELDS = ["finished", "family", "model_type", "title", "weights", "weights_file", "patch_set", "patches", "crypts", "glands", "merged_crypts", "merged_glands",
          "detections_saved", "seconds", "folder"]


def record(j, c, seconds):
    INDEX.mkdir(parents=True, exist_ok=True)
    f = INDEX / "jobs.csv"
    rows = list(csv.DictReader(open(f))) if f.is_file() else []
    key = (j["r"]["root"], j["r"]["path"], j["w"], j["s"])
    rows = [x for x in rows if (x["family"], x["model_type"], x["weights"], x["patch_set"]) != key]
    rows.append(dict(finished=datetime.now().isoformat(timespec="seconds"), family=key[0], model_type=key[1], title=j["r"]["title"], weights=j["w"], weights_file=j["wf"],
                     patch_set=j["s"], **c, seconds=round(seconds, 1), folder=str(j["final"].relative_to(ROOT))))
    with open(f, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)


def run_one(j, log):
    import visium_filled_overlays as vf
    t0 = time.time()
    if not j["final"].is_dir():
        cmd, env = command(j)
        (INDEX / "logs").mkdir(parents=True, exist_ok=True)
        with open(INDEX / "logs" / f"{j['slug']}.log", "w") as fh:
            p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
        parent = j["final"].parent
        cands = sorted(parent.glob(f"{j['s']}_2*"), key=lambda x: x.stat().st_mtime) if parent.is_dir() else []
        cands = [c for c in cands if status(c) == "DONE"]
        if p.returncode != 0 or not cands:
            log(f"FAILED (exit {p.returncode}) {j['slug']}; log: {INDEX / 'logs' / (j['slug'] + '.log')}")
            return False
        cands[-1].rename(j["final"])
    if status(j["final"]) != "DONE":
        log(f"FAILED (status {status(j['final'])}) {j['slug']}")
        return False
    raw = DATA / j["folder"]
    vf.make(j["final"], raw=raw, workers=12, title=f"{j['r']['title']}, {j['w']} weights")
    c = count(j["final"])
    record(j, c, time.time() - t0)
    log(f"done {j['slug']}: {c['crypts']} crypts, {c['glands']} glands above threshold ({c['patches']} patches with detections), {time.time() - t0:.0f} s")
    return True


def report():
    f = INDEX / "jobs.csv"
    if not f.is_file():
        sys.exit("no finished jobs")
    rows = list(csv.DictReader(open(f)))
    order = {k: i for i, k in enumerate([(r["root"], r["path"]) for r in RUNS])}
    rows.sort(key=lambda x: (order.get((x["family"], x["model_type"]), 99), list(SETS).index(x["patch_set"]), ["best", "last", "averaged"].index(x["weights"])))
    with open(INDEX / "counts.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    md = ["# Visium A1 inference: instances per model, weights and patch set", "",
          "Instances at or above the validated best-F1 thresholds. `merged` = after removing duplicates from overlapping patches (only the scripts that do this: photo models and FM); "
          "YOLO and the DINO arms: per-patch counts. Not scored: there is no annotation of these patches.", ""]
    for s in SETS:
        md += [f"## {s}", "", "| Model | Weights | Crypts | Glands | Crypts (merged) | Glands (merged) |", "|---|---|---|---|---|---|"]
        for x in rows:
            if x["patch_set"] == s:
                md.append(f"| {x['title']} | {x['weights']} | {x['crypts']} | {x['glands']} | {x['merged_crypts'] or '–'} | {x['merged_glands'] or '–'} |")
        md.append("")
    (INDEX / "counts.md").write_text("\n".join(md) + "\n")
    n = len(rows)
    (INDEX / "README.md").write_text(f"""# Visium A1 inference with every trained v3 model

Inference of all models run so far (YOLO to FM), best / last / averaged weights, on the A1 patches, with filled
overlays. Script: `src/benchmark/visium/visium_a1_inference.py` (its header says which models, weights and colour rules); overlays:
`src/benchmark/visium/visium_filled_overlays.py`. Started on {min(r['finished'] for r in rows)[:16]} (first job finished); {n} of {len(jobs())} jobs done.

- **Folders:** `results/<family>/v3/<model>_<images>/<best|last|averaged>/<patch set>/`. Inside: `overlays_filled/<patch>.jpg` (the
  regions filled, crypt yellow, gland cyan), `overview_filled.jpg` (all patches small), `detections.csv`, `predictions.json`,
  `summary.md`, `run_config.yaml` (thresholds, input, weights and their sha256).
- **Families:** yolo (P00 raw, P01 IHC-normalized, P02 H&E-normalized, P04 raw + stain augmentation), dino_yolo_sam (two arms, old Reinhard
  to IHC), maskrcnn, mask2former, unet, fm (frozen Hibou-L: raw / per stain / all to H&E; LoRA; all blocks fine-tuned; UNI; UNI2-h).
- **Colour:** models trained on raw RGB saw the raw patches, models trained on normalized photos the copies mapped the same way
  (`dataset/derived/v3/inference/reinhard_<x>/`, and the old-Reinhard canvases of the DINO arms). The pictures are drawn over the raw patches.
- **Pixel sizes:** small intestine final patches 0.5 µm/px (from their JSON files), old patches 0.1725, large intestine 1.2 µm/px (an estimate).
- **Counts:** `counts.md` / `counts.csv` (instances above the thresholds). Nothing is scored: these patches have no annotations.
- **Not included:** the control run (frozen second stage, still training), the U-Net on raw RGB (never run), SAM refinement.
- **Logs:** `logs/<job>.log`; table of all finished jobs with folder paths: `jobs.csv`.
""")
    print(f"report written: {INDEX}/README.md, counts.md, counts.csv ({n} of {len(jobs())} jobs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", help="only jobs whose slug contains this text (case-insensitive)")
    ap.add_argument("--limit", type=int, help="run at most N unfinished jobs")
    a = ap.parse_args()
    js = jobs()
    if a.only:
        js = [j for j in js if a.only.lower() in j["slug"].lower()]
    if a.list:
        for j in js:
            print(f"{'DONE' if done(j) else '    '} {j['slug']}  -> {j['final'].relative_to(ROOT)}")
        print(len(js), "jobs,", sum(done(j) for j in js), "done")
        return
    if a.report:
        return report()
    if not a.run:
        ap.error("give --list, --run or --report")
    INDEX.mkdir(parents=True, exist_ok=True)
    lf = open(INDEX / "driver.log", "a")

    def log(m):
        line = f"[{datetime.now():%F %T}] {m}"
        print(line, flush=True)
        lf.write(line + "\n")
        lf.flush()
    todo = [j for j in js if not done(j)]
    log(f"start: {len(todo)} of {len(js)} jobs to do (pid {os.getpid()}, node {os.uname().nodename})")
    n = 0
    for j in todo:
        if a.limit and n >= a.limit:
            break
        log(f"run {j['slug']}")
        try:
            run_one(j, log)
        except Exception as e:                                   # one job must not stop the others
            log(f"FAILED {j['slug']}: {type(e).__name__}: {e}")
        n += 1
    log(f"driver ended: {sum(done(j) for j in js)} of {len(js)} jobs done")
    report()


if __name__ == "__main__":
    main()
