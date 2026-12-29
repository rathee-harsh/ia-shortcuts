#!/usr/bin/env bash
# Apply the thesis models (trained on Bo) to a new patch set and collect the results.
# Run from the project folder:   bash run_secdata.sh
# (test_triton.sh runs this same script on dummy data, with the variables below changed)
#
# Expected layout (defaults, relative to this folder):
#   env.sif, *.py, cnn_utils/
#   data/patches_05_32/<case>.npy, <case>_mask.npy
#   data/labels.csv                              id, ruptured (yes/no or 1/0)
#   runs_for_secdata/cls/<CONFIG>/seed1..5/          best_model.pt, config.json, ...
#   runs_for_secdata/radiomics/bo_radiomics.csv      Bo radiomics features, window 0-600
#   runs_for_secdata/radiomics120/bo_radiomics.csv   Bo radiomics features, window 120-600
#   runs_for_secdata/handcrafted_{shape,all}_lr{,_120}/model.json   trained radiomics models
set -u
SIF=${SIF:-$PWD/env.sif}
SET=${SET:-secdata}                       # name of this external set in all outputs
ROOT=${ROOT:-runs_for_secdata}
DATA=${DATA:-data}
RESULTS=${RESULTS:-results}
LOGS=${LOGS:-logs}
PATCHES=$DATA/patches_05_32
LABELS=$DATA/labels_yesno.csv             # written in step 1 (the scripts expect no/yes)
GRADCAM_CONFIGS=${GRADCAM_CONFIGS:-S_scratch}

APP=apptainer; command -v apptainer >/dev/null || APP=singularity
B="--no-home -B $PWD --pwd $PWD"; [ -d /nfs ] && B="$B -B /nfs"
[ "${OFFLINE:-0}" = 1 ] && B="$B --net --network none"
RUN="$APP exec --nv $B $SIF python"
RUN_RAD="$APP exec $B $SIF /opt/conda/envs/radiomics/bin/python"
export MPLBACKEND=Agg MPLCONFIGDIR=$PWD/.mpl; mkdir -p .mpl "$LOGS" "$RESULTS"

step() { local n=$1; shift; echo -e "\n===== $n"; "$@" 2>&1 | tee "$LOGS/$n.log"
         [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAILED: $n (see $LOGS/$n.log)"; exit 1; }; }

# 1) labels -> no/yes (the models were trained with class names no,yes; positive = yes)
step 01_labels $RUN -c "
import pandas as pd
d = pd.read_csv('$DATA/labels.csv', dtype=str)
d['ruptured'] = d['ruptured'].str.strip().str.lower().map({'1': 'yes', '0': 'no', 'yes': 'yes', 'no': 'no'})
assert d['ruptured'].notna().all(), 'ruptured must be yes/no or 1/0'
d[['id', 'ruptured']].to_csv('$LABELS', index=False)
print(len(d), 'cases:', d['ruptured'].value_counts().to_dict())"

# 2) CNNs: every config/seed under $ROOT/cls -> $ROOT/cls/<C>/seed*/eval/${SET}_*
step 02_eval_cnn $RUN eval_external_rupture.py --root "$ROOT" --external "$SET=$PATCHES=$LABELS"

# 3) Grad-CAM (shape model only)
step 03_gradcam $RUN gradcam_rupture.py --root "$ROOT" --configs $GRADCAM_CONFIGS \
     --set "$SET=$PATCHES=$LABELS" --method gradcam --out_dir "$RESULTS/gradcam"

# 4) radiomics features of the new patches, both windows (radiomics env)
step 04_rad_w0   $RUN_RAD radiomics_features.py --set "$SET=$PATCHES=$LABELS" --window 0,600 \
     --out_dir "$RESULTS/radiomics_w0_600"
step 04_rad_w120 $RUN_RAD radiomics_features.py --set "$SET=$PATCHES=$LABELS" --window 120,600 \
     --out_dir "$RESULTS/radiomics_w120_600"

# 5) the already trained radiomics LR models (thesis model.json), applied without refitting
#    (the Bo Tr preprocessing is rebuilt from the Bo radiomics CSV)
step 05_rad_lr_w0   $RUN radiomics_baseline.py --internal "$ROOT/radiomics/bo_radiomics.csv" \
     --external "$SET=$RESULTS/radiomics_w0_600/${SET}_radiomics.csv" \
     --models rad_shape_lr rad_all_lr --out_root "$ROOT/handcrafted" \
     --saved rad_shape_lr="$ROOT/handcrafted_shape_lr" --saved rad_all_lr="$ROOT/handcrafted_all_lr"
step 05_rad_lr_w120 $RUN radiomics_baseline.py --internal "$ROOT/radiomics120/bo_radiomics.csv" \
     --external "$SET=$RESULTS/radiomics_w120_600/${SET}_radiomics.csv" \
     --models rad_shape_lr rad_all_lr --out_root "$ROOT/handcrafted" --suffix _120 \
     --saved rad_shape_lr="$ROOT/handcrafted_shape_lr_120" --saved rad_all_lr="$ROOT/handcrafted_all_lr_120"

# 6) metrics with bootstrap CIs, seed ensembles, comparisons
step 06_stats $RUN collect_rupture_stats.py --root "$ROOT" --out_dir "$RESULTS/stats"

echo -e "\nall done -> $RESULTS/stats/summary.md"