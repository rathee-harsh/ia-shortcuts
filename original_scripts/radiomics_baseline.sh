#!/bin/bash
#SBATCH --job-name=radiomics_baseline
#SBATCH --time=00:20:00          # CPU only, a few minutes
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/radiomics_baseline_%j.out

# Radiomics baselines (radiomics_baseline.py): rad_shape_lr (14 shape features, L2 LR),
# rad_all_lasso (107 features, LASSO LR, as Xie et al. 2023), rad_shape_gbt / rad_all_gbt (gradient boosting).
# Fit on Bo Tr, hyper-parameters chosen on Bo Ts, scored on Bo external and CMHA.
# Needs: radiomics_features.sh already run (CSVs moved into the data folders).
# Output: runs_rupture/handcrafted/<model>/ -> picked up by collect_rupture_results.py.

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"

python ia_stability/radiomics_features.py --out_dir "runs_rupture/radiomics_120" --workers 8 --window 120,600 \
  --set "internal=$BO/patches_05_32=$BO/labels_with_rupture.csv" \
  --set "boext=$BO/external/patches_05_32=$BO/external/labels_with_rupture.csv" \
  --set "cmha=$CMHA/patches_05_32=$CMHA/statistical_results/labels_with_rupture.csv" \
  --set "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv" \
  --set "ru_sacc=$RU/patches_05_32=$RU/labels_saccular.csv"

python ia_stability/radiomics_baseline.py \
  --internal "$BO/radiomics_120.csv" \
  --external "boext=$BO/external/radiomics_120.csv" \
  --external "cmha=$CMHA/statistical_results/radiomics_120.csv" \
  --external "ru=$RU/radiomics_120.csv" \
  --external "ru_sacc=$RU/radiomics_saccular_120.csv" \
  --out_root runs_rupture/handcrafted_120 \

python ia_stability/radiomics_baseline.py \
  --internal "$BO/radiomics.csv" \
  --external "boext=$BO/external/radiomics.csv" \
  --external "cmha=$CMHA/statistical_results/radiomics.csv" \
  --external "ru=$RU/radiomics.csv" \
  --external "ru_sacc=$RU/radiomics_saccular.csv" \
  --out_root runs_rupture/handcrafted \
