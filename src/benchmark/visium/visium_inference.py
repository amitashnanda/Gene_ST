#!/usr/bin/env python
"""Inference of every trained v3 model on every Visium patch set of patch_sets.yaml; runs only what is missing (small
intestine A1, B1, C1 and D1, large intestine A1 and A2).

  cd Gene_ST;  PY=/path/to/envs/spatial/bin/python
  $PY src/benchmark/visium/visium_inference.py --list                                      every job and its state (nothing runs)
  $PY src/benchmark/visium/visium_inference.py --run --gpu 0 --shard 0/4                   the missing jobs of shard 0 of 4 on GPU 0
  $PY src/benchmark/visium/visium_inference.py --overlays [--workers 24] [--shard 0/4]     pictures of all results: on the original patches (normalized models: again,
                                                                                    with a header that says so) and on the normalized images
  $PY src/benchmark/visium/visium_inference.py --report                                    counts.csv, counts.md, README.md of all results

Models: the 18 of visium_a1_inference.py (RUNS there), and UNI trained on all 2,009 photos (image set reinhard_he_fix: it reads the H&E copies;
no validation score exists, so thresholds 0.9 / 0.9 by hand = those of every weights file of the validated UNI run).
Commands, colour rule and layout as in visium_a1_inference.py: results/<category>/v3/<model>/<best|last|averaged>/<patch set>/.
Colour: models trained on raw RGB read the patches, the others the copies of normalize_patches.py (DINO arms: prepare_patches.py); these
must exist before (checked). YOLO and DINO slide coordinates: visium_slide_coordinates.py. Index: results/benchmark/v3/visium_20261125/.
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "src/benchmark/visium"), str(ROOT / "src/benchmark/tables"), str(ROOT / "src"), str(ROOT / "src/models")]
import patch_sets as ps  # noqa: E402
import visium_a1_inference as va  # noqa: E402
import visium_filled_overlays as vf  # noqa: E402
import visium_slide_coordinates as vs  # noqa: E402

INDEX = ROOT / "results" / "benchmark" / "v3" / "visium_20261125"
NEW_SETS = ("small_intestine_final_patches_1_A1", "large_intestine_final_patches_new_A1", "large_intestine_final_patches_new_A2")
# The remaining small-intestine slides (B1, C1 old patches; B1, C1, D1 final patches 1), all models, no annotation
BCD_SETS = ("small_intestine_old_patches_B1", "small_intestine_old_patches_C1", "small_intestine_final_patches_1_B1",
            "small_intestine_final_patches_1_C1", "small_intestine_final_patches_1_D1")
RUNS = va.RUNS + [
    dict(root="fm", path="uni_frozen_all2009_all_to_he_normalized", title="UNI frozen, all 2,009 photos, all mapped to H&E", kind="fm",
         run="runs/fm/v3/uni/uni_t448_um0.5+1_mask2former_reinhard_he_fix_all2009_s0_20261124_021613", copies="reinhard_he",
         weights=dict(best="best", last="last", averaged="avg_epoch020-060"), thr=(0.9, 0.9),
         sets=("small_intestine_old_patches_A1", "small_intestine_final_patches_A1") + NEW_SETS + BCD_SETS),
    # trained on all photos, raw RGB: final files fixed before the runs; thresholds by hand = those of the averaged files of the validated runs
    dict(root="fm", path="uni2h_frozen_all2009_raw_rgb", title="UNI2-h frozen, all 2,009 photos, raw RGB", kind="fm",
         run="runs/fm/v3/uni2_h/uni2_h_t448_um0.5+1_mask2former_all2009_s0_20261125_013237", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch020-080"), thr=(0.9, 0.9),
         sets=("small_intestine_old_patches_A1", "small_intestine_final_patches_A1") + NEW_SETS + BCD_SETS),
    dict(root="fm", path="hibou_l_frozen_all2009_raw_rgb", title="Hibou-L frozen, all 2,009 photos, raw RGB", kind="fm",
         run="runs/fm/v3/hibou_l/hibou_l_t448_um0.5+1_mask2former_all2009_s0_20261125_053350", copies=None,
         weights=dict(best="best", last="last", averaged="avg_epoch020-070"), thr=(0.9, 0.9),
         sets=("small_intestine_old_patches_A1", "small_intestine_final_patches_A1") + NEW_SETS + BCD_SETS),
    # U-Net on raw RGB: as the IHC-normalized U-Net, thresholds = the run's own validated ones
    dict(root="unet", path="r50_raw_rgb", title="U-Net R50, raw RGB", kind="photo", module="unet", run="runs/unet/v3/r50_raw_s0_20261126_122223",
         copies=None, weights=dict(best="best", last="last", averaged="avg_epoch020-080"))]
WEIGHTS = ("best", "last", "averaged")


def jobs():
    out = []
    for r in RUNS:
        for w, wf in r["weights"].items():
            for s, v in ps.SETS.items():
                if s in r.get("sets", ps.SETS):
                    out.append(dict(r=r, w=w, wf=wf, s=s, folder=v["patches"], um=v["um"], need=not v["um_in_json"], final=ROOT / "results" / r["root"] / "v3" / r["path"] / w / s,
                                    slug=f"{r['root']}__{r['path']}__{w}__{s}"))
    return out


def inferred(j):
    return j["final"].is_dir() and va.status(j["final"]) == "DONE" and (j["final"] / "predictions.json").is_file()


def copies_ready(j):
    """The pictures the model must see exist for every patch (None) or the folder that lacks some."""
    c = j["r"]["copies"]
    if not c:
        return None
    d = ps.canvases(j["s"]) / "images" if c == "old_reinhard" else ps.copies(j["s"], c.split()[0])
    return None if all((d / f"{f.stem}.png").is_file() for f in ps.files(j["s"])) else d


def run_one(j, gpu, log):
    t0 = time.time()
    lack = copies_ready(j)
    if lack:
        log(f"FAILED {j['slug']}: pictures missing in {lack}")
        return False
    cmd, env = va.command(j)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if j["r"].get("thr"):
        cmd += ["--thr-crypt", str(j["r"]["thr"][0]), "--thr-gland", str(j["r"]["thr"][1])]
    (INDEX / "logs").mkdir(parents=True, exist_ok=True)
    with open(INDEX / "logs" / f"{j['slug']}.log", "w") as fh:
        p = subprocess.run(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
    par = j["final"].parent
    cands = [c for c in sorted(par.glob(f"{j['s']}_2*"), key=lambda x: x.stat().st_mtime) if va.status(c) == "DONE"] if par.is_dir() else []
    if p.returncode != 0 or not cands:
        log(f"FAILED (exit {p.returncode}) {j['slug']}; log: {INDEX / 'logs' / (j['slug'] + '.log')}")
        return False
    cands[-1].rename(j["final"])
    vs.fix(j["final"])
    pictures(j, 8)
    c = va.count(j["final"])
    with open(INDEX / f"jobs_gpu{gpu}.csv", "a", newline="") as fh:
        csv.writer(fh).writerow([datetime.now().isoformat(timespec="seconds"), j["r"]["root"], j["r"]["path"], j["r"]["title"], j["w"], j["wf"], j["s"], c["patches"], c["crypts"], c["glands"], round(time.time() - t0, 1), j["final"].relative_to(ROOT)])
    log(f"done {j['slug']}: {c['crypts']} crypts, {c['glands']} glands above threshold, {time.time() - t0:.0f} s")
    return True


def pictures(j, workers):
    """Both kinds of filled overlays; -> (instances drawn on the original, instances drawn on the normalized images or None)."""
    title = f"{j['r']['title']}, {j['w']} weights"
    a = vf.make(j["final"], raw=ps.patches(j["s"]), workers=workers, title=title)
    b = vf.make(j["final"], raw=ps.patches(j["s"]), workers=workers, title=title, normalized=True) if j["r"]["copies"] else None
    n = lambda d: None if d is None else (sum(v[0] for v in d.values()), sum(v[1] for v in d.values()))   # noqa: E731
    return n(a), n(b)


def report():
    rows = []
    for j in jobs():
        if inferred(j):
            c = va.count(j["final"])
            rows.append(dict(category=j["r"]["root"], model=j["r"]["path"], title=j["r"]["title"], weights=j["w"], weights_file=j["wf"], patch_set=j["s"], crypts=c["crypts"], glands=c["glands"], merged_crypts=c["merged_crypts"],
                             merged_glands=c["merged_glands"], detections_saved=c["detections_saved"], folder=str(j["final"].relative_to(ROOT))))
    with open(INDEX / "counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["# Visium inference, all models and patch sets: instances at or above the validated thresholds", "", "Per patch; `merged` = after removing duplicates from overlapping patches (photo models and FM only). Scores against the manual annotation: "
          "`results/benchmark/v3/visium_20261125/scores/`.", ""]
    for s in ps.SETS:
        md += [f"## {s}", "", "| Model | Weights | Crypts | Glands | Crypts (merged) | Glands (merged) |", "|---|---|---|---|---|---|"]
        md += [f"| {x['title']} | {x['weights']} | {x['crypts']} | {x['glands']} | {'–' if x['merged_crypts'] is None else x['merged_crypts']} | {'–' if x['merged_glands'] is None else x['merged_glands']} |" for x in rows if x["patch_set"] == s] + [""]
    (INDEX / "counts.md").write_text("\n".join(md) + "\n")
    print(len(rows), "results in counts.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--overlays", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    js = [j for j in jobs() if not a.only or a.only.lower() in j["slug"].lower()]
    if a.list:
        todo = [j for j in js if not inferred(j)]
        for j in todo:
            print("missing", j["slug"], "" if copies_ready(j) is None else f"(pictures missing: {copies_ready(j)})")
        print(len(js), "jobs,", len(js) - len(todo), "there,", len(todo), "missing")
        return
    if a.report:
        return report()
    k, n = (int(x) for x in a.shard.split("/"))
    INDEX.mkdir(parents=True, exist_ok=True)
    lf = open(INDEX / ("driver.log" if a.run else "overlays.log"), "a")

    def log(m):
        line = f"[{datetime.now():%F %T}] [{'gpu ' + str(a.gpu) if a.run else 'shard ' + a.shard}] {m}"
        print(line, flush=True)
        lf.write(line + "\n")
        lf.flush()
    if a.overlays:
        mine = [j for i, j in enumerate([j for j in js if inferred(j)]) if i % n == k]
        bad = 0
        for j in mine:
            x, y = pictures(j, a.workers)
            c = va.count(j["final"])
            if x != (c["crypts"], c["glands"]) or (y is not None and y != x):
                bad += 1
                log(f"COUNT DIFFERS {j['slug']}: drawn {x} {y}, table {c['crypts']} {c['glands']}")
        log(f"{len(mine)} results drawn, {bad} with another count than their table")
        return
    if not a.run:
        ap.error("give --list, --run, --overlays or --report")
    todo = [j for i, j in enumerate(js) if i % n == k and not inferred(j)][: a.limit]      # shares of the whole list: the shards never meet
    log(f"start: {len(todo)} jobs (pid {os.getpid()}, node {os.uname().nodename})")
    ok = 0
    for j in todo:
        try:
            ok += bool(run_one(j, a.gpu, log))
        except Exception as e:                                   # one job must not stop the others
            log(f"FAILED {j['slug']}: {type(e).__name__}: {e}")
    log(f"ended: {ok} of {len(todo)} jobs done")


if __name__ == "__main__":
    main()
