#!/bin/bash
#SBATCH --job-name=ia_thesis
#SBATCH --time=06:00:00          # all stages; training alone is ~8 configs x 5 seeds x 30-45 min
#SBATCH --mem=48G
#SBATCH --cpus-per-task=12
#SBATCH --gpus=a100:1
#SBATCH --output=logs/ia_thesis_%j.out
#
# Shortcuts in Deep Learning Models for Intracranial Aneurysm Rupture Status Classification
# -- all experiments of the thesis, in order. One script, run by stage:
#
#   sbatch run_thesis.sh                     # every stage
#   sbatch run_thesis.sh train               # one stage
#   sbatch run_thesis.sh eval radiomics stats
#   CONFIGS="S_scratch C_scratch_full" sbatch run_thesis.sh train    # only some CNN configs
#
# Stages:
#   train      8 CNN configurations x 5 seeds, trained on Bo Tr, checkpoint selected on Bo Ts
#   eval       every trained CNN scored on the external sets (Bo external, CMHA, RU, RU saccular)
#   radiomics  PyRadiomics features (windows 0-600 and 120-600 HU) + L2 logistic-regression
#              baselines (14 shape / all 107 features), fitted on Bo Tr, C chosen on Bo Ts
#   gradcam    Grad-CAM, Grad-CAM++ and Score-CAM enrichment for C_scratch_full and C_hidesphere
#   rb         transfer test: Bo-trained shape models on Royal Brisbane TOF-MRA (stable / unstable)
#   stats      all metrics with patient-clustered bootstrap CIs, seed ensembles, comparisons
# Re-running is safe: finished training runs and evaluations are skipped.
#
# Prerequisites (data preparation, run once; see each script's docstring):
#   Bo internal   extract_files.py        -> $BO/patches_05_32/<id>.npy + <id>_mask.npy
#                 labels                  -> $BO/labels_with_rupture.csv (id, ruptured no/yes; Tr*/Ts* ids)
#   Bo external   extract_external_files.py, prepare_external_labels.py
#   CMHA          prepare_cmha_data.py, prepare_external_labels.py
#   RU            prepare_ru_data.py      (+ labels_saccular.csv: saccular subset of labels_with_rupture.csv)
#   RB            prepare_rb_data.py      -> $RB/patches_05_32/, $RB/labels_rb.csv, $RB/rb_radiomics.csv
#   Grad-CAM      <id>_vesselness.npy next to every external patch (--vessel_source file)
#
# Environment: the main env (torch, monai, SimpleITK, scikit-learn, scikit-image) and a separate
# radiomics env (pyradiomics 3.0.1, numpy<2, Python 3.11). Either the two mamba envs (default) or
# the container: PY="apptainer exec --nv --no-home -B /scratch -B $PWD --pwd $PWD env.sif python"
#                RAD_PY="apptainer exec --no-home -B /scratch -B $PWD --pwd $PWD env.sif /opt/conda/envs/radiomics/bin/python"

set -euo pipefail
mkdir -p logs

# ---------------- EDIT THESE ----------------
CODE=${CODE:-ia_stability}                              # folder with train_cnn.py, cnn_utils/, ...
ROOT=${ROOT:-runs_rupture}                              # all models and results
BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"
RB="/scratch/cs/medai/ratheeh1/rb_data"
CONFIGS=(${CONFIGS:-S_scratch C_scratch_full C_keep_r0 C_keep_r2 C_keep_r5 C_keep_r10 C_hidesphere C_full_w120})
SEEDS=(1 2 3 4 5)
GRADCAM_CONFIGS=(C_scratch_full C_hidesphere)
# --------------------------------------------

if [ -z "${PY:-}" ]; then                               # default: the mamba envs on Triton
  module load mamba
  eval "$(mamba shell hook --shell bash)"
  PY="$WRKDIR/envs/vae/bin/python"
  RAD_PY=${RAD_PY:-$WRKDIR/envs/radiomics/bin/python}
fi
RAD_PY=${RAD_PY:-$PY}

STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(train eval radiomics gradcam rb stats)
want() { local s; for s in "${STAGES[@]}"; do [ "$s" = "$1" ] && return 0; done; return 1; }

# external test sets: NAME=PATCH_DIR=LABELS_CSV
EXTERNAL=(
  "boext=$BO/external/patches_05_32=$BO/external/labels_with_rupture.csv"
  "cmha=$CMHA/patches_05_32=$CMHA/statistical_results/labels_with_rupture.csv"
  "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv"
  "ru_sacc=$RU/patches_05_32=$RU/labels_saccular.csv"
)

# ===================================================================== train
# Shared settings of every CNN (encoder of MONAI's AutoEncoder, 4 stages 32-64-64-64, stride 2,
# global average pooling, linear head; trained from scratch).
COMMON=(
  --data_dir "$BO/patches_05_32/" --labels_csv "$BO/labels_with_rupture.csv" --id_column id
  --target_column ruptured --task classification --num_classes 2
  --class_names no,yes --positive_class yes
  --class_weight balanced --cls_checkpoint_metric auroc
  --val_prefix Ts
  --head_type linear --pool_type avg --patch_size_vox 64
  --augmentations flip affine_rigid noise smooth --translate_vox 8
  --epochs 100 --early_stopping_patience 20 --batch_size 16
  --weight_decay 1e-2 --num_workers 10 --amp_dtype none
  --model_type scratch --channels 32,64,64,64 --strides 2,2,2,2 --lr 1e-4
)
W0=(--norm_hu_min 0 --norm_hu_max 600)          # HU window 0-600
W120=(--norm_hu_min 120 --norm_hu_max 600)      # blood-blind window 120-600

config_flags() {   # thesis configurations
  case "$1" in
    S_scratch)      echo "${W0[*]} --mask_injection mask_only --mask_suffix _mask" ;;   # IA mask only
    C_scratch_full) echo "${W0[*]}" ;;                                                  # full CTA patch
    C_keep_r0)      echo "${W0[*]} --context_ablation keep --context_radius_mm 0" ;;    # keep IA only
    C_keep_r2)      echo "${W0[*]} --context_ablation keep --context_radius_mm 2" ;;    # keep IA + 2 mm
    C_keep_r5)      echo "${W0[*]} --context_ablation keep --context_radius_mm 5" ;;
    C_keep_r10)     echo "${W0[*]} --context_ablation keep --context_radius_mm 10" ;;
    C_hidesphere)   echo "${W0[*]} --context_ablation hide --context_radius_mm 0 --context_region sphere" ;;
    C_full_w120)    echo "${W120[*]}" ;;                                                # full patch, 120-600 HU
    *) echo "unknown config $1" >&2; return 1 ;;
  esac
}

if want train; then
  for NAME in "${CONFIGS[@]}"; do
    read -r -a EXTRA <<< "$(config_flags "$NAME")"
    for SEED in "${SEEDS[@]}"; do
      OUT="$ROOT/cls/$NAME/seed$SEED"
      if [ -f "$OUT/val_predictions.csv" ]; then echo "[skip] $OUT"; continue; fi
      mkdir -p "$OUT"
      echo "===== train $NAME seed $SEED -> $OUT"
      $PY "$CODE/train_cnn.py" "${COMMON[@]}" "${EXTRA[@]}" --seed "$SEED" --output_dir "$OUT"
    done
  done
fi

# ===================================================================== eval
if want eval; then
  echo "===== external evaluation of all CNNs"
  EXT_ARGS=(); for e in "${EXTERNAL[@]}"; do EXT_ARGS+=(--external "$e"); done
  $PY "$CODE/eval_external_rupture.py" --root "$ROOT" --num_workers 8 "${EXT_ARGS[@]}"
fi

# ===================================================================== radiomics
if want radiomics; then
  SETS=(--set "internal=$BO/patches_05_32=$BO/labels_with_rupture.csv")
  for e in "${EXTERNAL[@]}"; do SETS+=(--set "$e"); done
  for W in "0,600:radiomics:handcrafted" "120,600:radiomics_120:handcrafted_120"; do
    IFS=: read -r WIN FEAT OUTR <<< "$W"
    echo "===== radiomics features, window $WIN -> $ROOT/$FEAT"
    $RAD_PY "$CODE/radiomics_features.py" --out_dir "$ROOT/$FEAT" --workers 8 --window "$WIN" "${SETS[@]}"
    EXT_ARGS=()
    for e in "${EXTERNAL[@]}"; do n=${e%%=*}; EXT_ARGS+=(--external "$n=$ROOT/$FEAT/${n}_radiomics.csv"); done
    echo "===== radiomics baselines (L2 LR), window $WIN -> $ROOT/$OUTR"
    $PY "$CODE/radiomics_baseline.py" --internal "$ROOT/$FEAT/internal_radiomics.csv" "${EXT_ARGS[@]}" \
      --models rad_shape_lr rad_all_lr --out_root "$ROOT/$OUTR"
  done
fi

# ===================================================================== gradcam
if want gradcam; then
  CAM_SETS=(); for e in "${EXTERNAL[@]:0:3}"; do CAM_SETS+=(--set "$e"); done      # boext, cmha, ru
  for METHOD in gradcam gradcampp scorecam; do
    echo "===== $METHOD on ${GRADCAM_CONFIGS[*]}"
    $PY "$CODE/gradcam_rupture.py" --root "$ROOT" --method "$METHOD" --configs "${GRADCAM_CONFIGS[@]}" \
      "${CAM_SETS[@]}" --out_dir "$ROOT/gradcam" --n_png 6 --save_maps --vessel_source file
  done
fi

# ===================================================================== rb
# Royal Brisbane (TOF-MRA, stable vs unstable): only the shape models transfer to MRA.
if want rb; then
  echo "===== RB: shape radiomics LR (fitted on Bo Tr) and S_scratch"
  $PY "$CODE/radiomics_baseline.py" --internal "$ROOT/radiomics_120/internal_radiomics.csv" \
    --external "rb=$RB/rb_radiomics.csv" --models rad_shape_lr --out_root "$ROOT/handcrafted_rb"
  $PY "$CODE/eval_external_rupture.py" --root "$ROOT" --external "rb=$RB/patches_05_32=$RB/labels_rb.csv" \
    --only "cls/S_scratch/" --num_workers 4
  $PY "$CODE/rb_summary.py" --pred_root "$ROOT/handcrafted_rb" --models rad_shape_lr \
    --cnn_root "$ROOT/cls" --cnn S_scratch
fi

# ===================================================================== stats
if want stats; then
  echo "===== statistics -> $ROOT/summary"
  $PY "$CODE/collect_rupture_stats.py" --root "$ROOT" --out_dir "$ROOT/summary"
fi

echo "done: ${STAGES[*]} ($(date +%H:%M))"