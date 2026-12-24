#!/bin/bash
# Start one run of this folder's model (protocol v3) in the background on this GPU node (it survives a closed terminal
# until the node is given back), or in the foreground (--foreground: a queue or a batch job waits for it).
# The same file serves src/models/maskrcnn, src/models/mask2former and src/models/unet: the model is the folder above scripts/.
#
#   bash src/models/<model>/scripts/run.sh <DEVICES> [options of src/models/<model>/train.py]
#   bash src/models/<model>/scripts/run.sh 0,1,2,3 --tag s0 --seed 0                 the benchmark run: IHC-normalized photos, four GPUs
#   bash src/models/<model>/scripts/run.sh 0,1,2,3 --resume runs/<model>/v3/<run>    continue a run that was cut off
#   bash src/models/<model>/scripts/run.sh 0,1,2,3 --finish runs/<model>/v3/<run>    only the scoring that is missing
#   bash src/models/<model>/scripts/run.sh cpu --overfit 8 --epochs 3 --val-every 1 --workers 2 --tag cputest     wiring test without a GPU
#
# Prints the run folder runs/<model>/v3/<arch>_<image set>[_tag]_<stamp>. Then:
#   tail -f <run>/run.log       milestones            tail -f <run>/console.log   everything the processes print
#   cat <run>/STATUS            RUNNING | EVALUATING | DONE | FAILED | FAILED_EVAL
#   kill -- -$(cat <run>/PID)   stop a background run (whole process group: the other GPUs' processes and data loaders)
set -euo pipefail
if [ $# -lt 1 ]; then sed -n '2,16p' "$0"; exit 1; fi
DEV=$1; shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)              # src/models/<model>
MODEL=$(basename "$HERE"); SRC=$(cd "$HERE/../.." && pwd); ROOT=$(dirname "$SRC")
RUNS=$ROOT/runs/$MODEL/v3
PY=${GENEST_PY:-/path/to/envs/spatial/bin/python}

FG=0; RUN=""; MODE=(); PASS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --foreground) FG=1; shift ;;                                   # run.sh option only (not passed to train.py)
    --resume|--finish) RUN=$(cd "$2" && pwd); MODE=("$1" "$RUN"); shift 2 ;;
    *) PASS+=("$1"); shift ;;
  esac
done
export PYTHONPATH=$SRC:$SRC/models${PYTHONPATH:+:$PYTHONPATH}
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
case "$DEV" in *,*) DEVARG=(--devices "$DEV") ;; *) DEVARG=(--device "$DEV") ;; esac
cd "$ROOT"
if [ -z "$RUN" ]; then
  NAME=$("$PY" -m "$MODEL.train" --name-only ${PASS[@]+"${PASS[@]}"})
  RUN=$RUNS/${NAME}_$(date +%Y%m%d_%H%M%S)
  mkdir -p "$RUN"
  MODE=(--run-dir "$RUN")
else
  case "$RUN" in "$RUNS"/*) ;; *) echo "run.sh: REFUSED: $RUN is not inside $RUNS" >&2; exit 2 ;; esac
fi
if [ "$FG" = 1 ]; then                # this shell becomes the training process
  echo $$ > "$RUN/PID"
  echo "$RUN"
  exec "$PY" -m "$MODEL.train" "${DEVARG[@]}" "${MODE[@]}" ${PASS[@]+"${PASS[@]}"} >> "$RUN/console.log" 2>&1 < /dev/null
fi
setsid nohup "$PY" -m "$MODEL.train" "${DEVARG[@]}" "${MODE[@]}" ${PASS[@]+"${PASS[@]}"} >> "$RUN/console.log" 2>&1 < /dev/null &
echo $! > "$RUN/PID"
echo "$RUN"
