#!/bin/bash
#SBATCH --job-name=rb_transfer
#SBATCH --time=01:00:00          # CPU only: ~24 masks, a few small model fits, CNN inference on ~24 patches
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/rb_transfer_%j.out

# Royal Brisbane transfer test: Bo-trained shape models (rupture status) scored on stable vs
# unstable aneurysms in TOF-MRA.
#   1) prepare_rb_data.py -> $RB/rb_radiomics.csv (14 shape features), $RB/rb_cases_qc.csv,
#                            $RB/patches_05_32/ (<id>.npy + <id>_mask.npy), $RB/labels_rb.csv
#   2) radiomics_baseline.py refits the shape models on Bo Tr exactly as before (deterministic, same
#      C chosen on Bo Ts) and scores rb -> runs_rupture/handcrafted_rb/ (handcrafted/ untouched)
#   3) eval_external.py scores the mask-only CNN (S_scratch, all seeds) on rb
#      -> runs_rupture/cls/S_scratch/seed*/eval/rb_predictions.csv
#   4) rb_summary.py -> AUROC + bootstrap CI for all of them

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

BO="/scratch/cs/medai/ratheeh1/bo_data_o"
RB="/scratch/cs/medai/ratheeh1/rb_data"
CNN="S_scratch"                  # mask-only CNN trained on Bo (rupture_trainable.sh config 0)

# python rb_data/prepare_rb_data.py --root "$RB/ds005096" --out_dir "$RB" \
#   --patch_dir "$RB/patches_05_32"

python ia_stability/radiomics_baseline.py --internal "$BO/radiomics_120.csv" \
  --external "rb=$RB/rb_radiomics.csv" \
  --models rad_shape_lr rad_shape_gbt --out_root runs_rupture/handcrafted_rb

python ia_stability/eval_external_rupture.py --root runs_rupture \
  --external "rb=$RB/patches_05_32=$RB/labels_rb.csv" \
  --only "cls/${CNN}/" --device cpu --num_workers 4 --overwrite

python ia_stability/rb_summary.py \
  --pred_root runs_rupture/handcrafted_rb --models rad_shape_lr rad_shape_gbt \
  --cnn_root runs_rupture/cls --cnn "$CNN"