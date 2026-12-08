#!/bin/bash
#SBATCH --job-name=rupture_probes
#SBATCH --time=02:00:00          # all probes run sequentially in ONE job (feature extraction + logistic regression)
#SBATCH --mem=48G
#SBATCH --cpus-per-task=12
#SBATCH --gpus=a100:1
#SBATCH --output=logs/rupture_probes_%j.out

# Frozen-encoder probes (frozen_finetune.py): pooled features extracted once,
# L2 logistic regression with C chosen on Bo Ts (validation AUROC).
# Deterministic, so one run per config (no seeds). Bo external is scored here
# if its labels file exists; CMHA afterwards with eval_finetune.py on each
# run's best_model.pt. Re-submitting is safe: finished probes are skipped.
#
#   AE1 (plain)          CTA: full, keep r0, hide r2
#   AE2 (anatomy-guided) CTA: full, keep r0, hide r2
#   AE3 (mask AE)        shape: IA mask (auto mask_only from the AE3 config)
#   CT-FM                CTA: full, keep r0, hide r2
#
# Needs the three AE pretraining runs to have finished (best_model.pt in each).
# CT-FM: weights download from Hugging Face on first use. If compute nodes have
# no internet, pre-download once on the login node:
#   python -c "from lighter_zoo import SegResEncoder; SegResEncoder.from_pretrained('project-lighter/ct_fm_feature_extractor')"

set -euo pipefail
mkdir -p logs

module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

# ---------------- EDIT THESE ----------------
DATA_DIR="/scratch/cs/medai/ratheeh1/bo_data_o/patches_05_32/"            # same dir as the trainable runs
LABELS_CSV="/scratch/cs/medai/ratheeh1/bo_data_o/labels_with_rupture.csv" # same file as the trainable runs
EXT_DIR="/scratch/cs/medai/ratheeh1/bo_data_o/patches_external/"          # Bo external set patches
EXT_LABELS_CSV="/scratch/cs/medai/ratheeh1/bo_data_o/labels_external.csv" # same columns/convention as LABELS_CSV
ID_COL="id"
TARGET_COL="ruptured"
CLASS_NAMES="no,yes"
POS_CLASS="yes"
AE_ROOT="runs_rupture"
OUT_ROOT="runs_rupture/probes"
# --------------------------------------------

COMMON=(
  --data_dir "$DATA_DIR" --labels_csv "$LABELS_CSV" --id_column "$ID_COL"
  --target_column "$TARGET_COL" --task classification --num_classes 2
  --class_names "$CLASS_NAMES" --positive_class "$POS_CLASS"
  --class_weight balanced
  --val_prefix Ts --pool_type avg --head_type linear --patch_size_vox 64
  --batch_size 16 --num_workers 10 --seed 42
  --logreg_select val
)
if [ -f "$EXT_LABELS_CSV" ] && [ -d "$EXT_DIR" ]; then
  COMMON+=(--logreg_external_data_dir "$EXT_DIR" --logreg_external_labels_csv "$EXT_LABELS_CSV")
  echo "[ext] scoring Bo external set from $EXT_DIR"
else
  echo "[ext] $EXT_LABELS_CSV or $EXT_DIR not found -- skipping external scoring (use eval_finetune.py later)"
fi

KEEP0=(--context_ablation keep --context_radius_mm 0)
HIDE2=(--context_ablation hide --context_radius_mm 2)

run_probe () {   # $1 = output name, rest = extra flags
  local NAME="$1"; shift
  local OUT="$OUT_ROOT/$NAME"
  if [ -f "$OUT/logreg_results.json" ]; then echo "[skip] $OUT"; return; fi
  mkdir -p "$OUT"
  echo "===== probe $NAME ====="
  python ia_stability/frozen_finetune.py "${COMMON[@]}" "$@" --output_dir "$OUT"
}

for ENC in ae1_cta_plain ae2_cta_ia_vessel; do
  PRE=(--model_type pretrained --run_dir "$AE_ROOT/$ENC")
  run_probe "${ENC}_full"   "${PRE[@]}"
  run_probe "${ENC}_keep0"  "${PRE[@]}" "${KEEP0[@]}"
  run_probe "${ENC}_hide2"  "${PRE[@]}" "${HIDE2[@]}"
done

run_probe "ae3_mask" --model_type pretrained --run_dir "$AE_ROOT/ae3_mask"

CTFM=(--model_type ctfm --input_norm hu)
run_probe "ctfm_full"  "${CTFM[@]}"
run_probe "ctfm_keep0" "${CTFM[@]}" "${KEEP0[@]}"
run_probe "ctfm_hide2" "${CTFM[@]}" "${HIDE2[@]}"