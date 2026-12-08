#!/bin/bash
#SBATCH --job-name=eval_ru
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/eval_ru_%j.out

# Scores the EXISTING models on the Russian set (RU); nothing is retrained. All results go through
# the normal pipeline -> collect_rupture_results.py picks up each split by name. Two label files
# over the SAME patches:
#   ru          all labelled aneurysms, ruptured yes/no                 (labels_with_rupture.csv)
#   ru_sacc     saccular aneurysms only                                 (labels_saccular.csv)
# (Don't want the subset? Delete step 1 and the ru_sacc lines below.)

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"
P="$RU/patches_05_32"

# # ---- 0. prerequisites
# n_img=$(ls "$P" | grep -Ev '_(mask|vesselness)\.npy$' | grep -c '\.npy$' || true)
# n_ves=$(ls "$P" | grep -c '_vesselness\.npy$' || true)
# echo "RU: $n_img patches, $n_ves vesselness files"
# if [ "$n_ves" -lt "$n_img" ]; then
#   echo "[WARN] $((n_img - n_ves)) patches have no _vesselness file: the vessel configs will FAIL on RU" \
#        "(the others still run). Run the Frangi script first if you want them."
# fi

# # ---- 1. label subsets (same columns as labels_with_rupture.csv)
# python -c "
# import pandas as pd
# ru = '$RU'
# d = pd.read_csv(f'{ru}/labels_with_rupture.csv', dtype={'id': str, 'patient_id': str})
# d = d[d['ruptured'].isin(['yes', 'no'])]
# s = d[d['saccular'].astype(str) == '1']
# s.to_csv(f'{ru}/labels_saccular.csv', index=False)
# for n, x in (('ru', d), ('ru_sacc', s)):
#     print(f'{n}: {len(x)} aneurysms, positives {int((x.ruptured == \"yes\").sum())}')
# "
SETS=( --external "ru=$P=$RU/labels_with_rupture.csv"
       --external "ru_sacc=$P=$RU/labels_saccular.csv" )

# # ---- 2. all trained models + probes
# python ia_stability/eval_external_rupture.py --root runs_rupture --num_workers 8 "${SETS[@]}"

# ---- 3. radiomics features (same settings as Bo / CMHA) + the saccular subset
# python ia_stability/radiomics_features.py --out_dir runs_rupture/radiomics --workers 8 \
#   --window 0,600 --set "ru=$P=$RU/labels_with_rupture.csv"
# cp runs_rupture/radiomics/ru_radiomics.csv "$RU/radiomics.csv"
# python -c "
# import pandas as pd
# ru = '$RU'
# r = pd.read_csv(f'{ru}/radiomics.csv', dtype={'case_id': str})
# for name, lab in (('saccular', 'labels_saccular.csv'),):
#     l = pd.read_csv(f'{ru}/{lab}', dtype={'id': str}).set_index('id')['ruptured']
#     x = r[r['case_id'].isin(l.index)].copy(); x['ruptured'] = x['case_id'].map(l)
#     x.to_csv(f'{ru}/radiomics_{name}.csv', index=False)
# "

# ---- 4. radiomics baselines (re-fitted on Bo Tr as before: deterministic, Bo numbers unchanged)
python ia_stability/radiomics_baseline.py \
  --internal "$BO/radiomics.csv" \
  --external "boext=$BO/external/radiomics.csv" \
  --external "cmha=$CMHA/statistical_results/radiomics.csv" \
  --external "ru=$RU/radiomics.csv" \
  --external "ru_sacc=$RU/radiomics_saccular.csv" \
  --out_root runs_rupture/handcrafted