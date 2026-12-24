#!/bin/bash
# Start one YOLO26-seg experiment in the background on this node (interactive GPU node), or in the foreground inside a
# Slurm batch job (--foreground: the job waits for training).
#
#   bash src/models/yolo/scripts/run.sh <EXP> <GPUS> [options of src/models/yolo/train.py]
#
#   bash src/models/yolo/scripts/run.sh P00 0                  P00 on GPU 0: original images, raw RGB, standard Ultralytics
#   bash src/models/yolo/scripts/run.sh P1 1,2,3              P1 on GPUs 1, 2 and 3 (add --time H to fit epochs + LR schedule to H h)
#   bash src/models/yolo/scripts/run.sh P1 1,2,3 --smoke large   GPU smoke test: largest images, 2 epochs, then evaluation
#   bash src/models/yolo/scripts/run.sh P1 cpu --smoke small   CPU smoke test
#   bash src/models/yolo/scripts/run.sh P1 0 --epochs 30 --seed 1 --tag s1   a named repeat: runs/yolo/v3/P1_s1_<stamp>
#   bash src/models/yolo/scripts/run.sh P1 1,2,3 --resume runs/yolo/v3/P1_s0_<stamp>    continue an interrupted run
#   bash src/models/yolo/scripts/run.sh P2 0,1,2,3 --foreground   inside a batch job: same run folder layout, no detaching
#
# Prints the run folder runs/yolo/v3/<EXP>_<stamp>[_smoke_<mode>]. Then:
#   tail -f <run>/run.log      milestones          tail -f <run>/console.log    Ultralytics progress
#   cat <run>/STATUS           RUNNING | EVALUATING | DONE | FAILED | FAILED_EVAL | STOPPED (resume it)
#   kill -- -$(cat <run>/PID)  stop the run (whole process group: DDP workers and data loaders included)
set -euo pipefail
if [ $# -lt 2 ]; then sed -n '2,16p' "$0"; exit 1; fi
EXP=$1; GPUS=$2; shift 2
SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
ROOT=$(dirname "$SRC")
RUNS=${GENEST_YOLO_RUNS:-$ROOT/runs/yolo/v3}   # keep in sync with paths.yolo_runs in src/configs/config_v3.yaml
PY=${GENEST_YOLO_PY:-/path/to/envs/bench_yolo26/bin/python}

RUN=""; SUFFIX=""; TAG=""; PASS=(); FG=0
while [ $# -gt 0 ]; do
  case "$1" in
    --foreground) FG=1; shift ;;                          # run.sh option only (not passed to train.py)
    --resume) RUN=$(cd "$2" && pwd); PASS+=(--resume); shift 2 ;;
    --smoke)  SUFFIX="_smoke_$2"; PASS+=(--smoke "$2"); shift 2 ;;
    --tag)    TAG="_$2"; shift 2 ;;                       # run-folder name only (not passed to train.py)
    *)        PASS+=("$1"); shift ;;
  esac
done
if [ -z "$RUN" ]; then
  RUN=$RUNS/${EXP}${TAG}_$(date +%Y%m%d_%H%M%S)${SUFFIX}
  mkdir -p "$RUN"
fi

export PYTHONPATH=$SRC:$SRC/models${PYTHONPATH:+:$PYTHONPATH}
export PYTHONNOUSERSITE=1 YOLO_AUTOINSTALL=False
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}   # less fragmentation: P1 canvases change size every step
cd "$RUN"                     # anything a library writes to the working directory stays inside the run folder
if [ "$FG" = 1 ]; then        # batch job: this shell becomes the training process (signals such as the walltime
  echo $$ > "$RUN/PID"        # SIGTERM reach it, so STATUS becomes STOPPED and the run can be resumed)
  echo "$RUN"
  exec "$PY" -m yolo.train --exp "$EXP" --gpus "$GPUS" --run-dir "$RUN" ${PASS[@]+"${PASS[@]}"} >> "$RUN/console.log" 2>&1 < /dev/null
fi
setsid nohup "$PY" -m yolo.train --exp "$EXP" --gpus "$GPUS" --run-dir "$RUN" ${PASS[@]+"${PASS[@]}"} \
  >> "$RUN/console.log" 2>&1 < /dev/null &
echo $! > "$RUN/PID"
echo "$RUN"
