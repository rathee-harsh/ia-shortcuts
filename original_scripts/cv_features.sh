#!/bin/bash
#SBATCH --job-name=cv_features
#SBATCH --time=00:30:00          # extraction ~20-30 min per new config; each fit pass a few minutes
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=a100:1
#SBATCH --output=logs/cv_features_%j.out

# Cross-fitted, rupture-trained deep features + radiomics (cv_features.py). Order:
#   1. python ia_stability/make_cv_folds.py --labels $BO/labels_with_rupture.csv \
#          --out_dir runs_rupture/cv_folds --k 5 --seed 0                       (once)
#   2. finetune.sh with CV_FOLDS=5 and CONFIGS=(<the config you want>)  (K fold models)
#   3. this script, with CONFIGS = those configs' NAMEs
#   4. collect_rupture_results.py
# Feature CSVs (also usable in your own scripts): runs_rupture/cv_features/<CONFIG>/
#   fold<k>_seed<s>/{heldout,val,boext,cmha,ru,ru_sacc}.csv
#   Columns: case_id, label, logit, prob, f000..  Use f* only WITHIN one fold model's folder.
# Models: runs_rupture/combined/<CONFIG>_cv__{dl, logit, rad_<R>+dl, rad_<R>+logit, rad_<R>_only}/
# Fits with every penalty in PENALTIES: l2 -> <CONFIG>_cv__*, l1 (LASSO) -> <CONFIG>_cv_l1__*
# (separate folders, nothing overwritten). Features are extracted once and cached.

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

CONFIGS=(C_keep_r2_w120)                     # NAMEs trained in CV mode (features extracted once, then cached)
PENALTIES=(l2)                # l2 = main (<CONFIG>_cv__*), l1 = LASSO check (<CONFIG>_cv_l1__*); drop one if not wanted
BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"            # lower-case, as in your last run

SETS=(
  --radiomics "internal=$BO/radiomics_120.csv"                       # blood-blind radiomics (120-600 HU)
  --radiomics "boext=$BO/external/radiomics_120.csv"
  --radiomics "cmha=$CMHA/statistical_results/radiomics_120.csv"
  --radiomics "ru=$RU/radiomics_120.csv"
  --radiomics "ru_sacc=$RU/radiomics_saccular_120.csv"
  --external "boext=$BO/external/patches_05_32=$BO/external/labels_with_rupture.csv"
  --external "cmha=$CMHA/patches_05_32=$CMHA/statistical_results/labels_with_rupture.csv"
  --external "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv"
  --external "ru_sacc=$RU/patches_05_32=$RU/labels_saccular.csv"
)

# per config: the first penalty also extracts the features (GPU); later ones reuse the cached
# CSVs and only refit. Cached configs (e.g. C_full_w120) are only refitted, never re-extracted.
for CONFIG in "${CONFIGS[@]}"; do
  EXTRACT=(--extract)
  for PEN in "${PENALTIES[@]}"; do
    echo "===== $CONFIG: fit with --penalty $PEN ====="
    python ia_stability/cv_features.py --root runs_rupture --config "$CONFIG" \
      --cv_dir runs_rupture/cv_folds "${EXTRACT[@]}" --fit --penalty "$PEN" --tag _rad120 "${SETS[@]}"
    EXTRACT=()
  done
done