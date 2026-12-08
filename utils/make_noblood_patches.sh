#!/bin/bash
#SBATCH --job-name=noblood
#SBATCH --time=01:00:00          # CPU: patch generation (minutes) + re-scoring the models
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/noblood_%j.out

# 'Is it blood?' counterfactual test (option 3):
#   1. for Bo external and CMHA, write patch folders where the blood-candidate tissue
#      (50-100 HU, outside aneurysm / lumen / bone / _vesselness / 1 mm rim) is replaced by
#      brain-like tissue (erase), and 3 control folders where the same number of random non-blood
#      voxels at the same distances from the aneurysm is replaced the same way (ctrl1-3);
#   2. re-score the trained models on them (eval_external_rupture.py -> eval/<set>_predictions.csv).
# Compare per model: AUROC / mean p(ruptured) of ruptured cases on <set> vs <set>_noblood vs
# <set>_ctrl1-3 (collect_rupture_results.py lists every split).
# Originals are never modified; _mask / _vesselness are symlinked into the new folders.

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
OUT="/scratch/cs/medai/ratheeh1/counterfactual"      # new patch folders go here
CONFIGS="C_scratch_full C_hidesphere C_keep_r2 C_keep_r5"

declare -A SRC=( [boext]="$BO/external/patches_05_32" [cmha]="$CMHA/patches_05_32" )
declare -A LAB=( [boext]="$BO/external/labels_with_rupture.csv"
                 [cmha]="$CMHA/statistical_results/labels_with_rupture.csv" )

EXT=()
for S in boext cmha; do
  python ia_stability/make_noblood_patches.py --patch_dir "${SRC[$S]}" --out_dir "$OUT/${S}_noblood" \
    --mode erase --link --workers 8
  EXT+=(--external "${S}_noblood=$OUT/${S}_noblood=${LAB[$S]}")
  for K in 1 2 3; do
    python ia_stability/make_noblood_patches.py --patch_dir "${SRC[$S]}" --out_dir "$OUT/${S}_ctrl$K" \
      --mode control --seed "$K" --link --workers 8
    EXT+=(--external "${S}_ctrl$K=$OUT/${S}_ctrl$K=${LAB[$S]}")
  done
done

python ia_stability/eval_external_rupture.py --root runs_rupture "${EXT[@]}" --only $CONFIGS --device cpu