#!/bin/bash
#SBATCH --job-name=global_features
#SBATCH --output=logs/global_features_%j.out
#SBATCH --error=logs/global_features_%j.err
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=03:00:00

set -uo pipefail   # deliberately NOT "set -e" -- see the per-combo error
# handling below: one failing combo must not kill the
# other combos in a sequential run.

DATA_DIR="CMHA_data/patches_05_32"
LABELS_CSV="CMHA_data/statistical_results/morphological_aneurysm_artery.csv"
ID_COLUMN="number"

CONFIGS=(
"dense_masked_v2_frozen;runs_new/multilabel_pred/ae_bo_masked_v2_ia_vessel_masked_avg_frozen_mlp_head"
"sparse_masked_topk2048_frozen;runs_new/multilabel_pred/sae_bo_masked_topk2048_ia_vessel_masked_avg_frozen_mlp_head"
"sparse_masked_topk2048_staged;runs_new/multilabel_pred/sae_bo_masked_topk2048_ia_vessel_masked_avg_staged_mlp_head"
"sparse_masked_topk512_frozen;runs_new/multilabel_pred/sae_bo_masked_topk512_ia_vessel_masked_avg_frozen_mlp_head"
"sparse_masked_topk512_staged;runs_new/multilabel_pred/sae_bo_masked_topk512_ia_vessel_masked_avg_staged_mlp_head"
"sparse_masked_topk128_frozen;runs_new/multilabel_pred/sae_bo_masked_topk128_ia_vessel_masked_avg_frozen_mlp_head"
"sparse_masked_topk128_staged;runs_new/multilabel_pred/sae_bo_masked_topk128_ia_vessel_masked_avg_staged_mlp_head"
)

FOLDS=(0 1 2 3 4)

TARGETS=("Aneurysm volume (V)" "EllipticityIndex" "NonSphericityIndex")

COMBOS=()
for cfg in "${CONFIGS[@]}"; do
for fold in "${FOLDS[@]}"; do
for target in "${TARGETS[@]}"; do
      COMBOS+=("${cfg};${fold};${target}")
done
done
done
TOTAL=${#COMBOS[@]}
echo "Total combinations: ${TOTAL}" 

n_done=0
n_skipped=0
n_failed=0

for i in "${!COMBOS[@]}"; do
  COMBO="${COMBOS[$i]}"
  IFS=';' read -r CONFIG_NAME RUN_DIR FOLD TARGET_NAME <<< "$COMBO"

  FINETUNE_DIR="${RUN_DIR}/fold_${FOLD}"
  TARGET_SLUG=$(echo "$TARGET_NAME" | tr -d '()' | tr ' /' '__')
  OUTPUT_DIR="runs_new/multilabel_pred/global_features/${CONFIG_NAME}/fold_${FOLD}/${TARGET_SLUG}"

echo
echo "[$((i + 1))/${TOTAL}] config=${CONFIG_NAME} fold=${FOLD} target='${TARGET_NAME}'"


if [ -f "${OUTPUT_DIR}/channel_importance_ranking.csv" ]; then
echo "  already done (${OUTPUT_DIR}/channel_importance_ranking.csv exists) -- skipping"
    n_skipped=$((n_skipped + 1))
continue
fi

echo "  finetune_dir=${FINETUNE_DIR}"
echo "  output_dir=${OUTPUT_DIR}"


if ! python ia_stability/analyze_global_features.py \
--finetune_dir "${FINETUNE_DIR}" \
--data_dir "${DATA_DIR}" \
--labels_csv "${LABELS_CSV}" \
--id_column "${ID_COLUMN}" \
--target_name "${TARGET_NAME}" \
--split all \
--top_n_channels 20 \
--device cuda \
--output_dir "${OUTPUT_DIR}" \
--num_workers 15; then
echo "  [FAIL] config=${CONFIG_NAME} fold=${FOLD} target='${TARGET_NAME}' -- see above for the error, continuing"
    n_failed=$((n_failed + 1))
continue
fi

  n_done=$((n_done + 1))
done

echo
echo "===================================================="
echo "Done: ${n_done} run, ${n_skipped} skipped (already had output), ${n_failed} failed"
echo "===================================================="
if [ "${n_failed}" -gt 0 ]; then
echo "Some combos failed -- grep this log for [FAIL] to see which, then check their finetune_dir has a valid best_model.pt/config.json."
fi