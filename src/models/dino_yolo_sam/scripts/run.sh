#!/bin/bash
# Detached launcher of a dino_yolo_sam stage: the process keeps running when the terminal closes.
#   bash src/models/dino_yolo_sam/scripts/run.sh distill [--gpus 0,1,2,3] [--epochs N] [--pool ssl_all|ssl_strict] [--tag NAME]
#   bash src/models/dino_yolo_sam/scripts/run.sh train --init coco --gpus 0
#   bash src/models/dino_yolo_sam/scripts/run.sh train --init dino --distill-run runs/dino_yolo_sam/v3/distill_<...> --gpus 1
#   bash src/models/dino_yolo_sam/scripts/run.sh eval --run runs/dino_yolo_sam/v3/train_<...> --device 0 [--sam --sam-sweep 0.6 0.7 0.9]
#   bash src/models/dino_yolo_sam/scripts/run.sh prepare --input <patch folder>          (CPU)
#   bash src/models/dino_yolo_sam/scripts/run.sh infer --run <train run> --input <patch folder> --um-per-px 0.1725 [--sam]
# Prints the console log path. Each stage writes its own run folder (STATUS, run.log) below runs/dino_yolo_sam/v3/.
# Stop a stage:  kill -- -$(cat <console log>.pid)
# GPU stages: on an interactive GPU node (no batch job is submitted by this script).
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
PKG=$ROOT/src/models/dino_yolo_sam
SPATIAL=/path/to/envs/spatial/bin/python
YOLO=/path/to/envs/bench_yolo26/bin/python
STAGE=${1:?stage: distill | train | eval | prepare | infer}; shift
case "$STAGE" in
  distill) PY=$SPATIAL; SCRIPT=distill.py ;;
  train)   PY=$YOLO;    SCRIPT=train.py ;;
  eval)    PY=$YOLO;    SCRIPT=evaluate.py ;;
  prepare) PY=$SPATIAL; SCRIPT=prepare_patches.py ;;
  infer)   PY=$YOLO;    SCRIPT=infer_patches.py ;;
  *) echo "unknown stage $STAGE"; exit 2 ;;
esac
LOGS=$ROOT/runs/dino_yolo_sam/v3/console
mkdir -p "$LOGS"
LOG=$LOGS/${STAGE}_$(date +%Y%m%d_%H%M%S).log
cd "$ROOT"
export PYTHONNOUSERSITE=1 YOLO_AUTOINSTALL=False YOLO_OFFLINE=1
export YOLO_CONFIG_DIR=$ROOT/runs/dino_yolo_sam/.ultralytics
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
setsid nohup "$PY" "$PKG/$SCRIPT" "$@" > "$LOG" 2>&1 < /dev/null &
echo $! > "$LOG.pid"
echo "$LOG"
