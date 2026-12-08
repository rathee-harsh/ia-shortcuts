#!/bin/bash
#SBATCH --job-name="lr_finder"
#SBATCH --time=00:05:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16

#SBATCH --gpus=a100:1
#SBATCH --output=logs/lr_finder.out

module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate $WRKDIR/envs/vae

# python ia_stability/lr_finder_ae.py\
#     --patch_dir bo_data_o/patches_05_32 --aux_heads ia vessel\
#     --vessel_suffix _vesselness \
#     --structure_weight 0.1 --strides 2,2,2 \
#     --norm_hu_min 0 --norm_hu_max 600 \
#     --batch_size 16 --num_workers 16 \
#     --lrfind_min 1e-7 --lrfind_max 1.0 --lrfind_iters 200 --lrfind_out ia_stability/utils/lr_find_ae.png

python ia_stability/lr_finder_finetune.py --stage head \
    --model_type scratch --encoder_arch ae --strides 2,2,2 --channels 32,64,64 \
    --normalize hu_window --norm_hu_min 0 --norm_hu_max 600 \
    --data_dir bo_data_o/patches_05_32 --labels_csv bo_data_o/labels.csv \
    --id_column "id" --target_column "volume_mm3" --pool_type dual \
    --output_dir runs_new/volume_prediction_bo/ae_bo_masked_v2_dual_pool_1 \
    --log_transform_target \
    --lrfind_min 1e-7 --lrfind_max 1.0 --lrfind_iters 200 --lrfind_out ia_stability/utils/lr_find_scratch.png