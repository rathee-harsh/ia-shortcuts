#!/usr/bin/env bash
# Apply the thesis models (trained on Bo) to the SECDATA cases and collect the results.
# Run from the project folder. Three ways:
#
#   1) Patches only (no segmentations yet):
#        TABLE=data/metadata.csv bash run_secdata.sh
#      00_prepare (prepare_secdata_patches.py) reads the table and writes data/patches_05_32/<id>.npy
#      (one patch per aneurysm, centred on its .mrk.json point) and data/labels.csv
#      (Stable_Unstable 1 -> yes, 0 -> no).
#
#   2) Patches + masks:
#        TABLE=data/metadata.csv MASK_DIR=/nfs/.../masks bash run_secdata.sh
#      as 1), then 00b_masks (prepare_secdata_masks.py) writes <id>_mask.npy for every aneurysm
#      that has a file <MASK_DIR>/<Patient_ID>_<IA_ID>.seg.nrrd; the others get no mask.
#
#   3) Reuse existing patches:
#        bash run_secdata.sh                       models + stats on the current data/
#        MASK_DIR=/nfs/.../masks bash run_secdata.sh   redo only the masks, then models + stats
#
# Evaluation sets:
#   $SET       all cases            -> the image CNNs that need no mask ($IMAGE_CONFIGS)
#   ${SET}_seg cases with a mask    -> every CNN, Grad-CAM, radiomics (only if any mask exists)
#
# Expected layout (defaults, relative to this folder):
#   env.sif, *.py, cnn_utils/
#   runs_for_secdata/cls/<CONFIG>/seed1..5/          best_model.pt, config.json, ...
#   runs_for_secdata/radiomics/bo_radiomics.csv      Bo radiomics features, window 0-600
#   runs_for_secdata/radiomics120/bo_radiomics.csv   Bo radiomics features, window 120-600
#   runs_for_secdata/handcrafted_{shape,all}_lr{,_120}/model.json   trained radiomics models
set -u
SIF=${SIF:-$PWD/env.sif}
SET=${SET:-secdata}                       # name of the external set in all outputs
ROOT=${ROOT:-runs_for_secdata}
DATA=${DATA:-data}
RESULTS=${RESULTS:-results}
LOGS=${LOGS:-logs}
PATCHES=$DATA/patches_05_32
LABELS=$DATA/labels_yesno.csv             # all cases (written in step 01)
LABELS_SEG=$DATA/labels_seg.csv           # cases with a mask (written in step 01)
GRADCAM_CONFIGS=${GRADCAM_CONFIGS:-S_scratch}
IMAGE_CONFIGS=${IMAGE_CONFIGS:-C_scratch_full C_full_w120}   # CNNs that do not use the mask
TABLE=${TABLE:-}                          # sheet for step 00 (.csv or .xlsx); empty = skip step 00
MASK_DIR=${MASK_DIR:-}                    # folder with <Patient_ID>_<IA_ID>.seg.nrrd; empty = skip 00b

B="--no-home -B $PWD --pwd $PWD"; [ -d /nfs ] && B="$B -B /nfs"
RUN="singularity exec --nv $B $SIF python"
RUN_RAD="singularity exec $B $SIF /opt/conda/envs/radiomics/bin/python"
export MPLBACKEND=Agg MPLCONFIGDIR=$PWD/.mpl; mkdir -p .mpl "$LOGS" "$RESULTS"

step() { local n=$1; shift; echo -e "\n===== $n"; "$@" 2>&1 | tee "$LOGS/$n.log"
         [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "FAILED: $n (see $LOGS/$n.log)"; exit 1; }; }

# 0) patches + labels from the sheet, then masks where a segmentation exists
if [ -n "$TABLE" ]; then
  step 00_prepare $RUN prepare_secdata_patches.py --table "$TABLE" --out_dir "$DATA"
fi
if [ -n "$MASK_DIR" ]; then
  step 00b_masks $RUN prepare_secdata_masks.py --out_dir "$DATA" --mask_dir "$MASK_DIR"
fi

# 1) labels -> no/yes (the models were trained with class names no,yes; positive = yes);
#    plus the subset of cases that have a mask
step 01_labels $RUN -c "
import os, pandas as pd
d = pd.read_csv('$DATA/labels.csv', dtype=str)
d['ruptured'] = d['ruptured'].str.strip().str.lower().map({'1': 'yes', '0': 'no', 'yes': 'yes', 'no': 'no'})
assert d['ruptured'].notna().all(), 'ruptured must be yes/no or 1/0'
d[['id', 'ruptured']].to_csv('$LABELS', index=False)
s = d[[os.path.exists(os.path.join('$PATCHES', i + '_mask.npy')) for i in d['id']]]
s[['id', 'ruptured']].to_csv('$LABELS_SEG', index=False)
print(len(d), 'cases:', d['ruptured'].value_counts().to_dict())
print(len(s), 'with a mask:', s['ruptured'].value_counts().to_dict())"
N_SEG=$(($(wc -l < "$LABELS_SEG") - 1))

# 2) image CNNs on all cases -> $ROOT/cls/<C>/seed*/eval/${SET}_*
ONLY=(); for c in $IMAGE_CONFIGS; do ONLY+=("cls/$c/"); done
step 02_eval_cnn $RUN eval_external_rupture.py --root "$ROOT" --external "$SET=$PATCHES=$LABELS" --only "${ONLY[@]}"

if [ "$N_SEG" -gt 0 ]; then
  SEG="${SET}_seg"
  # 3) every CNN on the cases with a mask -> eval/${SEG}_*
  step 03_eval_cnn_seg $RUN eval_external_rupture.py --root "$ROOT" --external "$SEG=$PATCHES=$LABELS_SEG"

  # 4) Grad-CAM (shape model)
  step 04_gradcam $RUN gradcam_rupture.py --root "$ROOT" --configs $GRADCAM_CONFIGS \
       --set "$SEG=$PATCHES=$LABELS_SEG" --method gradcam --out_dir "$RESULTS/gradcam"

  # 5) radiomics features, both windows (radiomics env)
  step 05_rad_w0   $RUN_RAD radiomics_features.py --set "$SEG=$PATCHES=$LABELS_SEG" --window 0,600 \
       --out_dir "$RESULTS/radiomics_w0_600"
  step 05_rad_w120 $RUN_RAD radiomics_features.py --set "$SEG=$PATCHES=$LABELS_SEG" --window 120,600 \
       --out_dir "$RESULTS/radiomics_w120_600"

  # 6) the already trained radiomics LR models (thesis model.json), applied without refitting
  step 06_rad_lr_w0   $RUN radiomics_baseline.py --internal "$ROOT/radiomics/bo_radiomics.csv" \
       --external "$SEG=$RESULTS/radiomics_w0_600/${SEG}_radiomics.csv" \
       --models rad_shape_lr rad_all_lr --out_root "$ROOT/handcrafted" \
       --saved rad_shape_lr="$ROOT/handcrafted_shape_lr" --saved rad_all_lr="$ROOT/handcrafted_all_lr"
  step 06_rad_lr_w120 $RUN radiomics_baseline.py --internal "$ROOT/radiomics120/bo_radiomics.csv" \
       --external "$SEG=$RESULTS/radiomics_w120_600/${SEG}_radiomics.csv" \
       --models rad_shape_lr rad_all_lr --out_root "$ROOT/handcrafted" --suffix _120 \
       --saved rad_shape_lr="$ROOT/handcrafted_shape_lr_120" --saved rad_all_lr="$ROOT/handcrafted_all_lr_120"
else
  echo -e "\nno masks in $PATCHES: only the image CNNs were run"
fi

# 7) metrics with bootstrap CIs, seed ensembles, comparisons (splits eval/$SET and eval/${SET}_seg)
step 07_stats $RUN collect_rupture_stats.py --root "$ROOT" --out_dir "$RESULTS/stats"

echo -e "\nall done -> $RESULTS/stats/summary.md"