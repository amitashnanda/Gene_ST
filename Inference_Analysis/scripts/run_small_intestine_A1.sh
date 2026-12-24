#!/bin/bash
# All steps of the crypt analysis on slide A1. CPU; about half an hour on 32 threads. Finished result folders (file DONE) are skipped by step 3; new results (a newly
# finished model in ../../results) are picked up by step 2. Nothing is predicted or trained here.
set -euo pipefail
cd "$(dirname "$0")/../small_intestine_A1"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
SC=/path/to/envs/sc_model/bin/python      # scanpy 1.11.5 (env spatial cannot import it: numba against numpy 2.2)
SP=/path/to/envs/spatial/bin/python
[ -f spots/spots_clustered.h5ad ] || $SC code/preprocess_spots.py      # spots: filter and clusters
$SP code/prepare_crypts.py                                       # predicted crypts on the slide (crypts_slide.json)
$SC code/extract_crypts.py --workers "${1:-24}"                  # barcodes, h5ad, pictures
$SP code/summarize.py                                              # tables
$SP code/check_outputs.py --masks
$SC code/check_outputs.py --files
