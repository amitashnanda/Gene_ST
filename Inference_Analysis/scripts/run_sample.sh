#!/bin/bash
# All steps of the crypt analysis of one sample (samples.py): bash Inference_Analysis/scripts/run_sample.sh <sample> [workers]. CPU only; nothing is predicted or trained here.
# Finished result folders (file DONE) are skipped by step 3, so the script can be run again after a stop; step 2 rewrites crypts_slide.json (fast).
set -euo pipefail
cd "$(dirname "$0")/../code_multi"
unset PYTHONPATH
export IA_SAMPLE="$1" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
W="${2:-24}"
SC=/path/to/envs/sc_model/bin/python      # scanpy 1.11.5 (env spatial cannot import it: numba against numpy 2.2)
SP=/path/to/envs/spatial/bin/python
HERE=$($SP -c "import common; print(common.HERE)")
DATA=$($SP -c "import common; print(common.DATA)")
mkdir -p "$HERE/logs"
echo "== $IA_SAMPLE -> $HERE ($(date '+%F %T'))"
[ -f "$DATA/filtered_feature_bc_matrix.h5" ] || $SP copy_data.py                     # Space Ranger counts and spatial/ of the section, checked by hash
[ -f "$HERE/spots/spots_clustered.h5ad" ] || $SC preprocess_spots.py                       # spots: filter and clusters
$SP prepare_crypts.py --workers "$W"                                                 # predicted crypts on the slide (crypts_slide.json)
$SC extract_crypts.py --workers "$W"                                                 # barcodes, h5ad, pictures
$SP summarize.py                                                                       # tables
$SP check_outputs.py --masks --positions
$SC check_outputs.py --files
$SC crypt_position.py                                                                # where in the crypt the spots lie
$SC cluster_markers.py                                                               # what the clusters are
echo "== $IA_SAMPLE done ($(date '+%F %T'))"
