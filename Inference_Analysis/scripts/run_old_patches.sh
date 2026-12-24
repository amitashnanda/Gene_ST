#!/bin/bash
# The crypt analysis of old patch sets: the final model only (fm/hibou_l_frozen_raw_rgb; averaged, best, last), steps 2 to 6 of code_multi,
# for the sample entries <section>_old_patches of samples.py: ./run_old_patches.sh [sample ...] (default: the two colon sections; the small intestine B1 and C1
# entries are small_intestine_B1_old_patches and small_intestine_C1_old_patches). Results beside final_patches_new: large_intestine_<A1|A2>/results/fm/hibou_l_frozen_raw_rgb/
# <weights>/old_patches; tables in large_intestine_<A1|A2>/summary/old_patches. Steps 1 and 7 belong to the section and are not run. Steps 4 and 5 see only the
# old_patches folders (only_old_patches.py), so the section's summary/ is neither read nor rewritten. The predictions must exist first.
set -euo pipefail
cd "$(dirname "$0")/../code_multi"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
SP=/path/to/envs/spatial/bin/python; SC=/path/to/envs/sc_model/bin/python; W=only_old_patches.py
SAMPLES=("$@"); [ ${#SAMPLES[@]} -gt 0 ] || SAMPLES=(large_intestine_A1_old_patches large_intestine_A2_old_patches)
for s in "${SAMPLES[@]}"; do
  export IA_SAMPLE=$s
  HERE=$($SP -c "import common; print(common.HERE)")
  {
    echo "== $s -> $HERE ($(date '+%F %T'))"
    $SP prepare_crypts.py --only fm/hibou_l_frozen_raw_rgb --workers 16
    $SC extract_crypts.py --only old_patches --workers 16
    $SP $W summarize.py
    $SP $W check_outputs.py --masks --positions
    $SC $W check_outputs.py --files
    $SC crypt_position.py
    echo "== $s done ($(date '+%F %T'))"
  } 2>&1 | tee -a "$HERE/logs/old_patches_$(date +%Y%m%d).log"
done
