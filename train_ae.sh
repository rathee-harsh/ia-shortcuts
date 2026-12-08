#!/bin/bash
#SBATCH --job-name=ae_pretrain
#SBATCH --array=0-2
#SBATCH --time=02:00:00          
#SBATCH --mem=64G
#SBATCH --cpus-per-task=16
#SBATCH --gpus=a100:1
#SBATCH --output=logs/ae_pretrain_%A_%a.out

# Three AE pretraining variants, one array task each:
#   0 = AE1  CTA in, reconstruction + SSIM only                      ("plain")
#   1 = AE2  CTA in, reconstruction + SSIM + IA head + vessel head   ("anatomy-guided")
#   2 = AE3  IA mask in, mask reconstruction (Dice+BCE)              ("shape")
# All: Bo Tr = train, Bo Ts = validation (checkpoint selection / early stopping),
# identical architecture (4 stride levels -> 64 x 4^3 latent for 64^3 patches),
# no spatial weighting.

set -euo pipefail
mkdir -p logs

module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

DATA_DIR="/scratch/cs/medai/ratheeh1/bo_data_o/patches_05_32/"
OUT_ROOT="runs_rupture"
LR="1e-4"
VESSEL_SUFFIX="_vesselness"      # CHECK: must match the vessel files in $DATA_DIR

# Shared by all three runs (architecture, split, optimisation)
COMMON=(
  --patch_dir "$DATA_DIR"
  --val_prefix Ts
  --channels 32,64,64,64 --strides 2,2,2,2
  --translate_vox 8
  --lr "$LR"
  --early_stopping_patience 25
  --epochs 150 --save_every 10 --batch_size 16
  --num_workers 15
  --seed 42
)

# Shared by the two CTA-input runs
CTA=(
  --input_source image
  --augmentations flip affine_rigid noise smooth
  --norm_hu_min 0 --norm_hu_max 600
  --structure_weight 0.1
)

case "$SLURM_ARRAY_TASK_ID" in
  0)
    python ia_stability/train_ae.py "${COMMON[@]}" "${CTA[@]}" \
      --output_dir "$OUT_ROOT/ae1_cta_plain"
    ;;
  1)
    python ia_stability/train_ae.py "${COMMON[@]}" "${CTA[@]}" \
      --aux_heads ia vessel --vessel_suffix "$VESSEL_SUFFIX" \
      --output_dir "$OUT_ROOT/ae2_cta_ia_vessel"
    ;;
  2)
    # Spatial augmentation only (intensity augs would be dropped anyway);
    # no HU window / SSIM flags, they don't apply to mask input.
    python ia_stability/train_ae.py "${COMMON[@]}" \
      --input_source mask \
      --augmentations flip affine_rigid \
      --output_dir "$OUT_ROOT/ae3_mask"
    ;;
  *)
    echo "Unknown array index $SLURM_ARRAY_TASK_ID" >&2
    exit 1
    ;;
esac