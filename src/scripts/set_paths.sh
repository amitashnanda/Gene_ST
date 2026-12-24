#!/bin/bash
# Put your own folders into the settings, launchers and scripts of this clone. Run it once after cloning, from anywhere:
#   bash src/scripts/set_paths.sh <folder of the conda environments> <cache folder>
#   bash src/scripts/set_paths.sh /data/me/envs /data/me/.cache
# Replaced in src/, Inference_Analysis/ and spatial_mapping/:
#   /path/to/Gene_ST  -> the folder of this clone
#   /path/to/envs     -> <folder of the conda environments>; the Python of an environment is then <folder>/<name>/bin/python
#   /path/to/cache    -> <cache folder> for Hugging Face, torch and Ultralytics
# Both are full paths without spaces. To start again: git checkout -- src Inference_Analysis spatial_mapping
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,9p' "${BASH_SOURCE[0]}"; exit 1; }
ENVS=${1%/}; CACHE=${2%/}
SELF=$(readlink -f "${BASH_SOURCE[0]}")
ROOT=$(cd "$(dirname "$SELF")/../.." && pwd)
for p in "$ENVS" "$CACHE" "$ROOT"; do
  case "$p" in /*) ;; *) echo "not a full path: $p" >&2; exit 2 ;; esac
  case "$p" in *[\#\&\\\ ]*) echo "path with a space or special character: $p" >&2; exit 2 ;; esac
done
cd "$ROOT"
N=0
while IFS= read -r -d '' f; do
  [ "$(readlink -f "$f")" = "$SELF" ] && continue
  sed -i -e "s#/path/to/Gene_ST#$ROOT#g" -e "s#/path/to/envs#$ENVS#g" -e "s#/path/to/cache#$CACHE#g" "$f"
  N=$((N + 1))
done < <(grep -rlZI "/path/to/" src Inference_Analysis spatial_mapping || true)
echo "$N files set: project $ROOT, environments $ENVS, cache $CACHE"
