#!/bin/bash
#SBATCH --job-name=radiomics
#SBATCH --time=00:30:00          # CPU only; ~5 min for ~1,700 patches with 8 workers
#SBATCH --mem=16G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/radiomics_%j.out

# PyRadiomics features as in Xie et al. 2023: 7 classes on the original image inside the IA mask,
# WL40/WW110 window (107 features per case). Nothing outside the aneurysm.
# One CSV per dataset in runs_rupture/radiomics/. Models are trained later.
# Needs: pip install pyradiomics   (in the same env)

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "radiomics"

BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"

python ia_stability/radiomics_features.py --out_dir "runs_rupture/radiomics_120" --workers 8 --window 120,600 \
  --set "internal=$BO/patches_05_32=$BO/labels_with_rupture.csv" \
  --set "boext=$BO/external/patches_05_32=$BO/external/labels_with_rupture.csv" \
  --set "cmha=$CMHA/patches_05_32=$CMHA/statistical_results/labels_with_rupture.csv" \
  --set "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv" \
  --set "ru_sacc=$RU/patches_05_32=$RU/labels_saccular.csv"