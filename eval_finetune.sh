#!/bin/bash
#SBATCH --job-name="eval_ae"
#SBATCH --time=00:08:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

#SBATCH --output=logs/eval_ae.out


module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate $WRKDIR/envs/vae

python ia_stability/eval_finetune.py \
  --finetune_dir "runs_new/multilabel_pred/sae_bo_masked_topk128_ia_vessel_masked_avg_frozen_mlp_head/fold_4" \
  --data_dir "CMHA_data/patches_05_32" \
  --labels_csv "CMHA_data/statistical_results/morphological_aneurysm_artery.csv" \
  --id_column "number" \
  --split test \
  --dump_predictions \
  --run_label "sparse_masked_topk128_frozen" \
  --output_dir "runs_new/multilabel_pred/sae_bo_masked_topk128_ia_vessel_masked_avg_frozen_mlp_head/fold_4/eval"

python ia_stability/eval_finetune.py \
  --finetune_dir "runs_new/multilabel_pred/sae_bo_masked_topk512_ia_vessel_masked_avg_frozen_mlp_head/fold_4" \
  --data_dir "CMHA_data/patches_05_32" \
  --labels_csv "CMHA_data/statistical_results/morphological_aneurysm_artery.csv" \
  --id_column "number" \
  --split test \
  --dump_predictions \
  --run_label "sparse_masked_topk512_frozen" \
  --output_dir "runs_new/multilabel_pred/sae_bo_masked_topk512_ia_vessel_masked_avg_frozen_mlp_head/fold_4/eval"