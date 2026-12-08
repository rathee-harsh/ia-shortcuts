#!/bin/bash
#SBATCH --job-name="analyze_features"
#SBATCH --time=00:05:00
#SBATCH --mem=64G

#SBATCH --output=logs/vae_reconstruction/analyze_features.out


module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate $WRKDIR/envs/vae

SAMPLE_ID=AHMU1218039

for fold in 0
do
        python ia_stability/analyze_single_sample.py \
        --finetune_dir runs_new/multilabel_pred/ae_bo_masked_v2_ia_vessel_masked_avg_frozen_mlp_head/fold_${fold} \
        --data_dir CMHA_data/patches_05_32\
        --labels_csv CMHA_data/statistical_results/morphological_aneurysm_artery.csv \
        --sample_id ${SAMPLE_ID} \
        --top_n_channels 8 \
        --output_dir sample_explanations/multilabel_pred/${SAMPLE_ID}/dense/fold_${fold} \
        --id_column number --target_column "NonSphericityIndex" --target_name "NonSphericityIndex"

        for topk in 2048 512 128
        do
                python ia_stability/analyze_single_sample.py \
                    --finetune_dir runs_new/multilabel_pred/sae_bo_masked_topk${topk}_ia_vessel_masked_avg_frozen_mlp_head/fold_${fold} \
                    --data_dir CMHA_data/patches_05_32 \
                    --labels_csv CMHA_data/statistical_results/morphological_aneurysm_artery.csv \
                    --sample_id ${SAMPLE_ID} \
                    --top_n_channels 8 \
                    --output_dir sample_explanations/multilabel_pred/${SAMPLE_ID}/sae_topk${topk}/fold_${fold} \
                    --id_column number --target_column "NonSphericityIndex" --target_name "NonSphericityIndex"
        done

done