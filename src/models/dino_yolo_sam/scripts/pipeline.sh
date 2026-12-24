#!/bin/bash
# The whole dino_yolo_sam pipeline (version 3: data protocol v3) on ONE node, in the foreground, on however many GPUs
# the node has (A100 40 GB is enough with 4 GPUs; ONE GPU needs the 80 GB card: the distillation then holds 26 GB):
#   1. DINOv3 -> YOLO26m backbone distillation on all GPUs, 750 epochs
#        4 GPUs: about 50 min (3.6 s per epoch);  1 GPU: about 1 h 53 (9.0 s per epoch)
#   2. YOLO26m-seg training arms {dino, coco} x seeds, one GPU per arm; with fewer GPUs than arms they run in turns.
#      Up to 200 epochs, early stopping with patience 50: 25 s per epoch (measured), so 42 min for 100 epochs and
#      84 min for 200. Then, per arm: best.pt, last.pt and every saved checkpoint scored on the 245 validation photos
#      (6 files at a time, about 2 min per file: 5 to 8 min), the saved checkpoints averaged into one file and scored,
#      <run>/eval/summary.md.
#   3. SAM-refined scoring of each best.pt (about 30 min per arm) and inference on the A1 patches, one GPU per arm
#   4. a summary table: results/dino_yolo_sam/v3/pipeline_<TAG>.md (arms, paired difference dino - coco, SAM);
#      CPU only, 10 to 20 min for a real run
# Expected in all. 4 GPUs, 2 seeds (4 arms): about 2 h 25 if the trainings stop near epoch 100, about 3 h 25 if they
# run all 200 epochs. 1 GPU (80 GB), 1 seed (2 arms): about 4 h 35 and about 6 h 10.
# Start it on a GPU node:
#   cd /path/to/Gene_ST && TAG=<name> bash src/models/dino_yolo_sam/scripts/pipeline.sh
#
# THE SAME CALL WITH THE SAME TAG CONTINUES a call that was cut off: a finished distillation is used again,
# a cut one continues from its last checkpoint (same GPUs), finished arms are kept, an arm whose training finished but
# whose scoring was cut is only scored, an arm cut DURING training is trained again from its start (its cut folder
# gets STATUS ABANDONED), SAM and inference run only where they are missing. Give TAG yourself for a real run: the
# default contains the job id, which is another one next time.
#
# A short test of all four stages in one call (its runs carry the tag; they are not results):
#   TAG=check DISTILL_EPOCHS=6 TRAIN_EPOCHS=3 TRAIN_SAVE_PERIOD=1 TRAIN_AVG_FIRST=2 SAM_LIMIT=4 bash src/models/dino_yolo_sam/scripts/pipeline.sh
# Settings (environment variables):
#   TAG                       name part of every run folder of this call (default: <pool>_j<job id>)
#   POOL=ssl_strict|ssl_all   images for the distillation. ssl_strict (751) leaves out the 109 validation photos of
#                             GTEX / UniToPatho / Dataverse; ssl_all (860) = every image of those sets (config default).
#   SEEDS="0 1"               training seeds; each seed trains one dino arm and one coco arm
#                             (default: "0 1" on 4 or more GPUs, "0" on fewer)
#   GPUS="0 1 2 3"            GPUs to use (default: all that nvidia-smi lists)
#   DISTILL_RUN=<folder>      use this finished distillation run instead of stage 1
#   ONLY_DISTILL=1            stop after stage 1 (a later call with the same TAG goes on from there)
#   SAM=1|0                   stage 3 SAM scoring on/off
#   DISTILL_EPOCHS, TRAIN_EPOCHS, TRAIN_PATIENCE   overrides (default: config.yaml: 750; 200 with patience 50)
#   TRAIN_SAVE_PERIOD, TRAIN_AVG_FIRST             short tests only (train.py --save-period / --avg-first-epoch)
#   SCORE_JOBS                weights files of an arm scored at the same time (default: config.yaml, 6)
#   SAM_LIMIT                 SAM scoring on only N validation photos (short test; default: all 245)
#   INFER_INPUT, INFER_UM     patch folder for stage 3 inference and its µm per pixel (default: old_patches_A1 at
#                             0.1725; INFER_INPUT= empty skips the inference)
# Every stage writes its own run folder (STATUS, run.log); a failed stage does not stop the stages that do not need it.
# Exit code: 0 = every arm DONE and the summary written; 1 = something is missing (call again); 2, 3 = not started.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
PKG=$ROOT/src/models/dino_yolo_sam
RUNS=$ROOT/runs/dino_yolo_sam/v3
RESULTS=$ROOT/results/dino_yolo_sam/v3
SPATIAL=/path/to/envs/spatial/bin/python
YOLO=/path/to/envs/bench_yolo26/bin/python
POOL=${POOL:-ssl_strict}
SAM=${SAM:-1}
read -r -a GPU_LIST <<< "$(echo "${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader)}" | tr ',\n' '  ')"
NGPU=${#GPU_LIST[@]}
GCSV=$(IFS=,; echo "${GPU_LIST[*]}")
if [ -z "${SEEDS:-}" ]; then if [ "$NGPU" -ge 4 ]; then SEEDS="0 1"; else SEEDS="0"; fi; fi
TAG=${TAG:-${POOL#ssl_}_j${SLURM_JOB_ID:-manual$(date +%H%M)}}
INFER_INPUT=${INFER_INPUT-$ROOT/dataset/inference_dataset/small_intestine/old_patches/old_patches_A1}
INFER_UM=${INFER_UM:-0.1725}
LOGS=$RUNS/console
mkdir -p "$LOGS"
cd "$ROOT"
export PYTHONNOUSERSITE=1 YOLO_AUTOINSTALL=False YOLO_OFFLINE=1
export YOLO_CONFIG_DIR=$ROOT/runs/dino_yolo_sam/.ultralytics
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
say() { echo "[$(date '+%F %T')] $*"; }
status() { cut -d' ' -f1 "$1/STATUS" 2>/dev/null || echo "-"; }
newest() { ls -d "$@" 2>/dev/null | tail -n 1; }

if [ "$NGPU" -lt 1 ]; then say "no GPU found: stopping"; exit 2; fi
say "pipeline $TAG on $(hostname): pool $POOL, seeds '$SEEDS', $NGPU GPU(s) [$GCSV], SAM $SAM"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

# ---- one call per tag at a time ------------------------------------------------------------------------------------------
LOCK=$LOGS/pipeline_$TAG.lock
if [ -f "$LOCK" ]; then
  read -r lh lp _ < "$LOCK"
  if [ "$lh" = "$(hostname)" ] && grep -qa "pipeline.sh" "/proc/$lp/cmdline" 2>/dev/null; then
    say "tag $TAG is being run by process $lp on this node ($LOCK): stopping"; exit 3
  fi
  last=$(ls -t "$LOGS"/*"$TAG"* 2>/dev/null | head -n 1)
  age=$(( $(date +%s) - $(stat -c %Y "${last:-$LOCK}") ))
  if [ "$lh" != "$(hostname)" ] && [ -n "$(squeue -h -u "$USER" -w "$lh" -t R -o %i 2>/dev/null)" ] && [ "$age" -lt 1800 ] \
     && [ "${FORCE:-0}" != 1 ]; then
    say "tag $TAG seems to be running on $lh (a job of yours runs there; its logs changed $age s ago): stopping. FORCE=1 goes on anyway"
    exit 3
  fi
  say "continuing tag $TAG (the earlier call on $lh, process $lp, has ended)"
fi
echo "$(hostname) $$ $(date '+%F %T')" > "$LOCK"
trap 'rm -f "$LOCK"' EXIT
trap 'trap - TERM INT; say "stopped by a signal"; rm -f "$LOCK"; kill 0' TERM INT

# ---- 1. distillation -------------------------------------------------------------------------------------------------
if [ -n "${DISTILL_RUN:-}" ]; then
  DR=$(readlink -f "$DISTILL_RUN"); DST=$(status "$DR")
  if [ "$DST" = DONE ]; then say "stage 1: using the distillation $DR"
  else say "stage 1: DISTILL_RUN=$DR has STATUS $DST, not DONE: the dino arms are skipped"; fi
else
  DR=$(newest "$RUNS"/distill_"$TAG"_2*); DST=$(status "${DR:-/nonexistent}")
  if [ "$DST" = DONE ]; then
    say "stage 1: the distillation of this tag is done already: $DR"
  elif pgrep -u "$USER" -f "distill.py .*--tag $TAG( |\$)" > /dev/null; then
    say "stage 1: a distillation of tag $TAG is still running on this node: stopping"; exit 3
  else
    if [ -n "$DR" ] && [ -f "$DR/checkpoints/last.ckpt" ] \
       && [ "$(awk '$1 == "gpus:" {print $2; exit}' "$DR/run_config.yaml" | tr -d "'\"")" = "$GCSV" ]; then
      say "stage 1: continuing the cut distillation $DR from its last checkpoint (console: $LOGS/distill_$TAG.log)"
      "$SPATIAL" "$PKG/distill.py" --resume "$DR" >> "$LOGS/distill_$TAG.log" 2>&1
    else
      [ -n "$DR" ] && say "stage 1: $DR (STATUS $DST) cannot be continued (no checkpoint yet, or other GPUs): starting again"
      say "stage 1: distillation on GPU(s) $GCSV (console: $LOGS/distill_$TAG.log)"
      "$SPATIAL" "$PKG/distill.py" --gpus "$GCSV" --pool "$POOL" --tag "$TAG" ${DISTILL_EPOCHS:+--epochs $DISTILL_EPOCHS} \
        >> "$LOGS/distill_$TAG.log" 2>&1
    fi
    DR=$(newest "$RUNS"/distill_"$TAG"_2*); DST=$(status "${DR:-/nonexistent}")
    say "stage 1 ended: ${DR:-no run folder} STATUS $DST"
  fi
fi
[ -n "$DR" ] && [ -f "$DR/run.log" ] && grep -a "load check\|student_init\|train loss" "$DR/run.log" | tail -n 3 | cut -c1-260
if [ "${ONLY_DISTILL:-0}" = 1 ]; then
  say "ONLY_DISTILL=1: stopping after stage 1 (distillation STATUS $DST); the same call without ONLY_DISTILL goes on"
  [ "$DST" = DONE ]; exit $?
fi

# ---- 2. training arms: one GPU per arm, $NGPU arms at a time ---------------------------------------------------------------
say "stage 2: training arms ($NGPU at a time)"
ARMS=(); i=0
for s in $SEEDS; do
  for init in dino coco; do
    if [ "$init" = dino ] && [ "$DST" != DONE ]; then say "  dino seed $s skipped: distillation STATUS $DST"; continue; fi
    ARMS+=("$init:$s")
    R=$(newest "$RUNS"/train_"${init}"_"${TAG}"_s"${s}"_2*); ST=$(status "${R:-/nonexistent}")
    if [ "$ST" = DONE ]; then say "  $init seed $s: done already ($R)"; continue; fi
    if [ -n "$R" ] && [ -f "$R/PID" ] && grep -qa "dino_yolo_sam/train.py" "/proc/$(cat "$R/PID")/cmdline" 2>/dev/null; then
      say "  $init seed $s is still running on this node (process $(cat "$R/PID"), $R): stopping"; exit 3
    fi
    g=${GPU_LIST[$((i % NGPU))]}
    CON=$LOGS/train_${init}_${TAG}_s$s.log
    if [ -n "$R" ] && grep -qs '"epochs_run"' "$R/summary.json"; then
      "$YOLO" "$PKG/train.py" --finish "$R" --gpus "$g" --curves ${SCORE_JOBS:+--score-jobs $SCORE_JOBS} >> "$CON" 2>&1 &
      say "  $init seed $s: its training had finished ($R, STATUS $ST); scoring on GPU $g (pid $!, console: $CON)"
    else
      if [ -n "$R" ]; then
        echo "ABANDONED $(date '+%F %T') (cut during training at STATUS $ST; the arm was started again)" > "$R/STATUS"
        say "  $init seed $s: $R was cut during training (STATUS $ST): the arm starts again"
      fi
      extra=(); [ "$init" = dino ] && extra=(--distill-run "$DR")
      "$YOLO" "$PKG/train.py" --init "$init" "${extra[@]}" --gpus "$g" --seed "$s" --tag "${TAG}_s$s" --curves \
        ${TRAIN_EPOCHS:+--epochs $TRAIN_EPOCHS} ${TRAIN_PATIENCE:+--patience $TRAIN_PATIENCE} \
        ${TRAIN_SAVE_PERIOD:+--save-period $TRAIN_SAVE_PERIOD} ${TRAIN_AVG_FIRST:+--avg-first-epoch $TRAIN_AVG_FIRST} \
        ${SCORE_JOBS:+--score-jobs $SCORE_JOBS} >> "$CON" 2>&1 &
      say "  $init seed $s on GPU $g (pid $!, console: $CON)"
    fi
    i=$((i + 1))
    if [ $((i % NGPU)) -eq 0 ]; then wait; else sleep 3; fi
  done
done
wait
RUNDIRS=(); NOT_DONE=0
for a in "${ARMS[@]}"; do
  IFS=: read -r init s <<< "$a"
  R=$(newest "$RUNS"/train_"${init}"_"${TAG}"_s"${s}"_2*); ST=$(status "${R:-/nonexistent}")
  say "  $init seed $s: ${R:-no run folder} STATUS $ST"
  [ -n "$R" ] && RUNDIRS+=("$R")
  [ "$ST" = DONE ] || NOT_DONE=$((NOT_DONE + 1))
done
[ "${#ARMS[@]}" -eq $(( 2 * $(echo $SEEDS | wc -w) )) ] || NOT_DONE=$((NOT_DONE + 1))

# ---- 3. SAM scoring and inference: one GPU per arm, $NGPU arms at a time ---------------------------------------------------
say "stage 3: SAM scoring (SAM=$SAM) and inference (${INFER_INPUT:-skipped})"
if [ -n "$INFER_INPUT" ] && [ ! -f "$ROOT/dataset/derived/v3/dino_yolo_sam/inference/${INFER_INPUT#$ROOT/dataset/inference_dataset/}/canvas.csv" ]; then
  "$SPATIAL" "$PKG/prepare_patches.py" --input "$INFER_INPUT" > "$LOGS/prepare_$TAG.log" 2>&1 || say "  patch preparation failed (see $LOGS/prepare_$TAG.log)"
fi
need_sam() { [ "$SAM" = 1 ] && [ ! -f "$1/eval_sam/summary.json" ]; }
# Inference results, in the layout of every model: $RESULTS/<arm>/best/<patch set>/ (patch set = the folder
# below dataset/inference_dataset with _ for /). A finished one is found by the run and the input its run_config.yaml names, whatever its folder is called.
INFER_REAL=$([ -z "$INFER_INPUT" ] || readlink -f "$INFER_INPUT")
infer_done() {   # $1 = run folder
  local c
  for c in "$RESULTS"/*/best/*/run_config.yaml; do
    [ -f "$c" ] && grep -qs "^DONE" "$(dirname "$c")/STATUS" && grep -qxF "exp: $(basename "$1")" "$c" && grep -qxF "input: $INFER_REAL" "$c" && return 0
  done
  return 1
}
need_infer() { [ -n "$INFER_INPUT" ] && ! infer_done "$1"; }
infer_name() {   # $1 = run folder -> <arm>/best/<patch set>
  local n s arm
  n=$(basename "$1"); s=${INFER_REAL#"$ROOT"/dataset/inference_dataset/}; s=${s#/}; s=${s//\//_}; s=${s/old_patches_old_patches/old_patches}
  case "$n" in train_dino_*) arm=dino_distilled ;; *) arm=coco_init ;; esac
  n=${n#train_*_}; n=${n%_[0-9]*_[0-9]*}                       # <tag>_s<seed>
  echo "${arm}_ihc_normalized_old_reinhard_$n/best/$s"
}
i=0
for R in "${RUNDIRS[@]}"; do
  n=$(basename "$R")
  if [ "$(status "$R")" != DONE ] || [ ! -f "$R/train/weights/best.pt" ]; then say "  $n: STATUS $(status "$R"): skipped"; continue; fi
  if ! need_sam "$R" && ! need_infer "$R"; then say "  $n: done already"; continue; fi
  g=${GPU_LIST[$((i % NGPU))]}
  (
    if need_sam "$R"; then
      "$YOLO" "$PKG/evaluate.py" --run "$R" --weights best --device "$g" --sam --sam-sweep 0.8 ${SAM_LIMIT:+--limit $SAM_LIMIT} \
        >> "$LOGS/sam_$n.log" 2>&1 || say "  $n: SAM scoring failed (see $LOGS/sam_$n.log)"
    fi
    if need_infer "$R"; then
      out=$(infer_name "$R")
      if "$YOLO" "$PKG/infer_patches.py" --run "$R" --input "$INFER_INPUT" --um-per-px "$INFER_UM" --device "$g" --name "$out" >> "$LOGS/infer_$n.log" 2>&1; then
        made=$(newest "$RESULTS/$out"_2*); [ -n "$made" ] && [ ! -e "$RESULTS/$out" ] && mv "$made" "$RESULTS/$out"      # without the time stamp
      else
        say "  $n: inference failed (see $LOGS/infer_$n.log)"
      fi
    fi
  ) &
  say "  $n on GPU $g (pid $!, consoles: $LOGS/sam_$n.log, $LOGS/infer_$n.log)"
  i=$((i + 1))
  if [ $((i % NGPU)) -eq 0 ]; then wait; fi
done
wait
for R in "${RUNDIRS[@]}"; do
  [ "$(status "$R")" = DONE ] || continue
  if need_sam "$R"; then NOT_DONE=$((NOT_DONE + 1)); fi
  if need_infer "$R"; then NOT_DONE=$((NOT_DONE + 1)); fi
done

# ---- 4. summary --------------------------------------------------------------------------------------------------------
OUT=$RESULTS/pipeline_$TAG.md
"$YOLO" "$PKG/summarize.py" --tag "$TAG" --out "$OUT" ${DR:+--distill-run "$DR"} "${RUNDIRS[@]}" \
  || { say "summary failed"; NOT_DONE=$((NOT_DONE + 1)); }
if [ "$NOT_DONE" -eq 0 ]; then say "pipeline $TAG finished; summary: $OUT"; exit 0; fi
say "pipeline $TAG ended with $NOT_DONE part(s) missing (see above); the same call with TAG=$TAG continues. Summary so far: $OUT"
exit 1
