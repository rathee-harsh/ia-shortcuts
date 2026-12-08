#!/bin/bash
#SBATCH --job-name=rupture_train
#SBATCH --time=01:00:00          # normal mode: 1 config x 5 seeds (~30-45 min each)
#SBATCH --mem=48G
#SBATCH --cpus-per-task=12
#SBATCH --gpus=a100:1
#SBATCH --output=logs/rupture_train_%j.out

# Trainable rupture-status models (finetune.py + ft_utils/). One job: loops over CONFIGS,
# 5 seeds each. Re-submitting is safe: finished seeds are skipped.
# To (re)run a config: put its number in CONFIGS and uncomment its case line.
#
# ---- MAIN (thesis) ----
#   Shape only (no CTA)
#    0  S_scratch        IA mask only
#   11  S_iavessel       IA mask UNION vessel mask (one channel)
#   Full input
#    1  C_scratch_full   full CTA patch
#   Context ablation: keep
#    2  C_keep_r0        keep only the aneurysm (r = 0 mm)
#    3  C_keep_r2        keep aneurysm + 2 mm
#    4  C_keep_r5        keep aneurysm + 5 mm
#    5  C_keep_r10       keep aneurysm + 10 mm
#   14  C_keepv_r0       keep only IA + vessel lumen
#   Context ablation: hide
#   18  C_hidesphere     hide the minimum enclosing sphere of the IA (margin 0)
#   19  C_hidespherev    hide that sphere + vessel mask dilated 1 mm
#   Blood-blind window (HU < 120 clipped: blood / brain / CSF indistinguishable)       [NEW]
#   20  C_full_w120      full CTA patch, window 120-600 HU
#   21  C_hidesphere_w120  as 18, window 120-600 HU
#   22  C_full_w200      optional sensitivity check: window 200-600 HU (shrinks partial-volume edges)
#   Improving the blood-blind model (run in CV mode, compare via cv_features.py)            [NEW]
#   24  C_full_w120_mpool  as 20, masked average pooling over the aneurysm (--pool_type masked_avg)
#   25  C_full_w120_aux    as 20, + auxiliary targets: 8 radiomics shape / intensity descriptors
#                          of the aneurysm regressed by a second linear head (--aux_weight 0.5)
#   Robust blood-blind model (normal mode, 5 seeds -> ens_auroc)                            [NEW]
#   26  C_keep_r2_w120_rob  window 120-600, keep IA + 2 mm, IA mask as 2nd input channel, noise 0.05
#   27  C_keep_r5_w120_rob  as 26 with IA + 5 mm
#   28  C_keep_r2_w120      control for 26: window 120-600, keep IA + 2 mm ONLY (no mask channel,
#                           default noise 0.02) -> isolates the effect of the context restriction
#   29  C_keepv_r2_w120     window 120-600, keep (IA UNION vessel) + 2 mm, no extra channels
#
# ---- CROSS-FITTING MODE (deep features + radiomics, cv_features.py) ----
#   CV_FOLDS=K > 0: every config in CONFIGS is trained once per fold k on
#   $CV_DIR/labels_train_fold<k>.csv (Bo Tr without fold k's scans + Ts as validation), seeds
#   CV_SEEDS, into $CV_OUT_ROOT/<NAME>/fold<k>/seed<s>/. Folds: make_cv_folds.py (run once).
#   Works for ANY config below. CV_FOLDS=0 = normal training into $OUT_ROOT.
#
# ---- PRETRAINING COMPARISON ----
#    8  C_ae1_ft         CTA, init from AE1 (plain), staged fine-tuning
#    9  C_ae2_ft         CTA, init from AE2 (anatomy-guided), staged fine-tuning
#   10  S_ae3_ft         shape, init from AE3 (mask AE), staged fine-tuning
#
# ---- ARCHIVED (trained; results kept for the appendix, not rerun) ----
#    6  C_hide_r2        hide aneurysm + 2 mm (EDT outline)
#    7  S_hole_r2        control for 6: 2 mm-dilated mask only
#   12  C_hidesphere_r2  hide enclosing sphere + 2 mm
#   13  S_sphere_r2      control for 12: that sphere only
#   15  C_keepv_r2       keep IA + vessel + 2 mm
#   16  C_hidev_r2       hide IA + vessel + 2 mm
#   17  S_holev_r2       control for 16: (IA U vessel) dilated 2 mm only
#
# Vessel = <id>_vesselness.npy (IA-connected Frangi, raw-scale threshold 0.05 at generation);
# every non-zero voxel is vessel -> threshold 0 (strict >). Use the SAME _vesselness files
# for Bo internal, Bo external and CMHA -- not CMHA's _vessel.
#
# Train = Bo Tr, validation (checkpoint selection) = Bo Ts. External sets are scored
# afterwards with eval_external.sh, then collect_rupture_results.py.

set -euo pipefail
mkdir -p logs

module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

# ---------------- EDIT THESE ----------------
DATA_DIR="/scratch/cs/medai/ratheeh1/bo_data_o/patches_05_32/"
LABELS_CSV="/scratch/cs/medai/ratheeh1/bo_data_o/labels_with_rupture.csv"
ID_COL="id"
TARGET_COL="ruptured"
CLASS_NAMES="no,yes"
POS_CLASS="yes"
AE_ROOT="runs_rupture"               # where the AE1/AE2/AE3 pretraining runs live
OUT_ROOT="runs_rupture/cls"
WD="1e-2"
SEEDS=(1 2 3 4 5)
CONFIGS=(30)                         # C_keep_r2_w120 in CV mode for the fusion (cv_features.sh)
CV_FOLDS=0                           # 0 = normal training; K = cross-fitting (make_cv_folds.py --k K first)
CV_DIR="runs_rupture/cv_folds"       # make_cv_folds.py output
CV_SEEDS=(1)                         # seeds per fold (1 = K trainings per config; 5 = 5K)
CV_OUT_ROOT="runs_rupture/cls_cv"    # separate from cls/: fold models are not scored as normal runs
# Learning-curve mode (make_lc_subsets.py first). Non-empty LC_FRACS overrides CV and normal mode:
# every config is trained on $LC_DIR/labels_lc_f<f>_d<s>.csv with seed s (draw = seed), into
# $OUT_ROOT/<NAME>_lc<f>/seed<s>/ -> scored by eval_external.sh like any normal run. The 100% point
# is the normal run of the config (seeds LC_SEEDS).
LC_FRACS=()                          # e.g. (25 50 75); empty = off
LC_SEEDS=()
LC_DIR="runs_rupture/lc_subsets"
# --------------------------------------------

COMMON=(
  --data_dir "$DATA_DIR" --labels_csv "$LABELS_CSV" --id_column "$ID_COL"
  --target_column "$TARGET_COL" --task classification --num_classes 2
  --class_names "$CLASS_NAMES" --positive_class "$POS_CLASS"
  --class_weight balanced --cls_checkpoint_metric auroc
  --val_prefix Ts
  --head_type linear --pool_type avg --patch_size_vox 64
  --augmentations flip affine_rigid noise smooth --translate_vox 8
  --epochs 100 --early_stopping_patience 20 --batch_size 16
  --weight_decay "$WD" --num_workers 10 --amp_dtype none
)
SCRATCH=(
  --model_type scratch --channels 32,64,64,64 --strides 2,2,2,2
  --norm_hu_min 0 --norm_hu_max 600 --lr 1e-4
)
# same scratch setup with a blood-blind HU window (everything < lower bound -> 0 after scaling)
SCRATCH_W120=(
  --model_type scratch --channels 32,64,64,64 --strides 2,2,2,2
  --norm_hu_min 120 --norm_hu_max 600 --lr 1e-4
)
SCRATCH_W200=(
  --model_type scratch --channels 32,64,64,64 --strides 2,2,2,2
  --norm_hu_min 200 --norm_hu_max 600 --lr 1e-4
)
FT=(
  --model_type pretrained --finetune_mode staged --freeze_epochs 5
  --lr 1e-3 --encoder_lr 1e-4
)
# IA + vessel as ONE binary channel (input) / as the ablation region
IAV_INPUT=(--mask_suffix _mask _vesselness --mask_thresholds 0.5 0 --mask_union)
IAV_REGION=(--context_mask_suffix _mask _vesselness --context_mask_thresholds 0.5 0)
# Enclosing sphere (fitted to the IA only) UNION vessel mask dilated 1 mm
# Auxiliary targets for config 25: label-free aneurysm descriptors from the radiomics CSV
# (standardised on each run's TRAIN split; sizes log1p-transformed). All inside the aneurysm,
# so nothing below 120 HU outside it is added back.
AUX_CSV="/scratch/cs/medai/ratheeh1/bo_data_o/radiomics.csv"
AUX=(--aux_csv "$AUX_CSV" --aux_id_column case_id --aux_weight 0.5
     --aux_columns ia__shape_VoxelVolume ia__shape_Maximum3DDiameter ia__shape_SurfaceVolumeRatio
                   ia__shape_Sphericity ia__shape_Elongation ia__shape_Flatness
                   ia__firstorder_Median ia__firstorder_90Percentile
     --aux_log_columns ia__shape_VoxelVolume ia__shape_Maximum3DDiameter ia__shape_SurfaceVolumeRatio)
# Robust blood-blind setup for 26/27: stronger Gaussian noise (0.05 on the [0,1] scale of the
# 120-600 window = ~24 HU; was 0.02 = ~10 HU). --augmentations is repeated here because argparse
# keeps the LAST value (the list in COMMON is replaced, so all augmentations are listed again).
# IA mask as a 2nd input channel (--in_channels set automatically from --mask_suffix).
ROBUST=(--augmentations flip affine_rigid noise smooth --noise_std 0.05
        --mask_injection concat --mask_suffix _mask --mask_thresholds 0.5)
SPHERE_V=(--context_region sphere --context_sphere_add_suffix _vesselness
          --context_sphere_add_thresholds 0 --context_sphere_add_dilate_mm 1)

for CFG in "${CONFIGS[@]}"; do
  case "$CFG" in
    # ================= MAIN =================
    # -- shape only --
    # 0) NAME=S_scratch;       EXTRA=("${SCRATCH[@]}" --mask_injection mask_only --mask_suffix _mask) ;;
    # 11) NAME=S_iavessel;     EXTRA=("${SCRATCH[@]}" --mask_injection mask_only "${IAV_INPUT[@]}") ;;
    # -- full CTA --
    # 1) NAME=C_scratch_full;  EXTRA=("${SCRATCH[@]}") ;;
    # -- keep --
    # 2) NAME=C_keep_r0;       EXTRA=("${SCRATCH[@]}" --context_ablation keep --context_radius_mm 0) ;;
    # 3) NAME=C_keep_r2;       EXTRA=("${SCRATCH[@]}" --context_ablation keep --context_radius_mm 2) ;;
    # 4) NAME=C_keep_r5;       EXTRA=("${SCRATCH[@]}" --context_ablation keep --context_radius_mm 5) ;;
    # 5) NAME=C_keep_r10;      EXTRA=("${SCRATCH[@]}" --context_ablation keep --context_radius_mm 10) ;;
    # 14) NAME=C_keepv_r0;     EXTRA=("${SCRATCH[@]}" --context_ablation keep --context_radius_mm 0 "${IAV_REGION[@]}") ;;
    # -- hide --
    # 18) NAME=C_hidesphere;   EXTRA=("${SCRATCH[@]}" --context_ablation hide --context_radius_mm 0 --context_region sphere) ;;
    # 19) NAME=C_hidespherev;  EXTRA=("${SCRATCH[@]}" --context_ablation hide --context_radius_mm 0 "${SPHERE_V[@]}") ;;
    # -- blood-blind window (NEW) --
    20) NAME=C_full_w120;       EXTRA=("${SCRATCH_W120[@]}") ;;
    21) NAME=C_hidesphere_w120; EXTRA=("${SCRATCH_W120[@]}" --context_ablation hide --context_radius_mm 0 --context_region sphere) ;;
    22) NAME=C_full_w200;       EXTRA=("${SCRATCH_W200[@]}") ;;
    # -- improving the blood-blind model (NEW) --
    24) NAME=C_full_w120_mpool; EXTRA=("${SCRATCH_W120[@]}" --pool_type masked_avg) ;;
    25) NAME=C_full_w120_aux;   EXTRA=("${SCRATCH_W120[@]}" "${AUX[@]}") ;;
    # -- robust blood-blind model (NEW): limited context + mask channel + stronger noise --
    26) NAME=C_keep_r2_w120_rob; EXTRA=("${SCRATCH_W120[@]}" --context_ablation keep --context_radius_mm 2 "${ROBUST[@]}") ;;
    27) NAME=C_keep_r5_w120_rob; EXTRA=("${SCRATCH_W120[@]}" --context_ablation keep --context_radius_mm 5 "${ROBUST[@]}") ;;
    28) NAME=C_keep_r2_w120;     EXTRA=("${SCRATCH_W120[@]}" --context_ablation keep --context_radius_mm 2) ;;
    29) NAME=C_keepv_r2_w120;    EXTRA=("${SCRATCH_W120[@]}" --context_ablation keep --context_radius_mm 2 "${IAV_REGION[@]}") ;;
    30) NAME=C_keep_r0_w120; EXTRA=("${SCRATCH_W120[@]}" --context_ablation keep --context_radius_mm 0 ) ;;

    # ========= PRETRAINING COMPARISON =========
    # 8) NAME=C_ae1_ft;        EXTRA=("${FT[@]}" --run_dir "$AE_ROOT/ae1_cta_plain") ;;
    # 9) NAME=C_ae2_ft;        EXTRA=("${FT[@]}" --run_dir "$AE_ROOT/ae2_cta_ia_vessel") ;;
    # 10) NAME=S_ae3_ft;       EXTRA=("${FT[@]}" --run_dir "$AE_ROOT/ae3_mask") ;;

    # ================ ARCHIVED ================
    # 6) NAME=C_hide_r2;       EXTRA=("${SCRATCH[@]}" --context_ablation hide --context_radius_mm 2) ;;
    # 7) NAME=S_hole_r2;       EXTRA=("${SCRATCH[@]}" --mask_injection mask_only --mask_suffix _mask --mask_dilate_mm 2) ;;
    # 12) NAME=C_hidesphere_r2; EXTRA=("${SCRATCH[@]}" --context_ablation hide --context_radius_mm 2 --context_region sphere) ;;
    # 13) NAME=S_sphere_r2;    EXTRA=("${SCRATCH[@]}" --mask_injection mask_only --mask_suffix _mask --mask_shape sphere --context_radius_mm 2) ;;
    # 15) NAME=C_keepv_r2;     EXTRA=("${SCRATCH[@]}" --context_ablation keep --context_radius_mm 2 "${IAV_REGION[@]}") ;;
    # 16) NAME=C_hidev_r2;     EXTRA=("${SCRATCH[@]}" --context_ablation hide --context_radius_mm 2 "${IAV_REGION[@]}") ;;
    # 17) NAME=S_holev_r2;     EXTRA=("${SCRATCH[@]}" --mask_injection mask_only "${IAV_INPUT[@]}"
    #                                 --mask_dilate_mm 2 --mask_dilate_suffix _mask _vesselness) ;;

    *) echo "unknown or inactive config $CFG (uncomment its case line)" >&2; exit 1 ;;
  esac

  if [ "${#LC_FRACS[@]}" -gt 0 ]; then
    for F in "${LC_FRACS[@]}"; do
      for SEED in "${LC_SEEDS[@]}"; do
        LC_LABELS="$LC_DIR/labels_lc_f${F}_d${SEED}.csv"
        if [ ! -f "$LC_LABELS" ]; then
          echo "missing $LC_LABELS: run make_lc_subsets.py first" >&2; exit 1
        fi
        OUT="$OUT_ROOT/${NAME}_lc${F}/seed$SEED"
        if [ -f "$OUT/val_predictions.csv" ]; then echo "[skip] $OUT already finished"; continue; fi
        mkdir -p "$OUT"
        echo "===== $NAME ${F}% of Tr, draw/seed $SEED -> $OUT ====="
        python ia_stability/finetune.py "${COMMON[@]}" "${EXTRA[@]}" --labels_csv "$LC_LABELS" \
          --seed "$SEED" --output_dir "$OUT"
      done
    done
    continue
  fi
  if [ "$CV_FOLDS" -gt 0 ]; then
    # (a second --labels_csv overrides the one in COMMON: argparse keeps the last value)
    for ((K = 0; K < CV_FOLDS; K++)); do
      FOLD_LABELS="$CV_DIR/labels_train_fold$K.csv"
      if [ ! -f "$FOLD_LABELS" ]; then
        echo "missing $FOLD_LABELS: run make_cv_folds.py --k $CV_FOLDS --out_dir $CV_DIR first" >&2; exit 1
      fi
      for SEED in "${CV_SEEDS[@]}"; do
        OUT="$CV_OUT_ROOT/$NAME/fold$K/seed$SEED"
        if [ -f "$OUT/val_predictions.csv" ]; then echo "[skip] $OUT already finished"; continue; fi
        mkdir -p "$OUT"
        echo "===== $NAME fold $K seed $SEED -> $OUT ====="
        python ia_stability/finetune.py "${COMMON[@]}" "${EXTRA[@]}" --labels_csv "$FOLD_LABELS" \
          --seed "$SEED" --output_dir "$OUT"
      done
    done
    continue
  fi
  for SEED in "${SEEDS[@]}"; do
    OUT="$OUT_ROOT/$NAME/seed$SEED"
    if [ -f "$OUT/val_predictions.csv" ]; then
      echo "[skip] $OUT already finished"
      continue
    fi
    mkdir -p "$OUT"
    echo "===== $NAME seed $SEED -> $OUT ====="
    python ia_stability/finetune.py "${COMMON[@]}" "${EXTRA[@]}" \
      --seed "$SEED" --output_dir "$OUT"
  done
done
echo "all done ($(date +%H:%M))"