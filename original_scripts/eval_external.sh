#!/bin/bash
#SBATCH --job-name=rupture_eval_ext
#SBATCH --time=00:10:00          # ~65 models x 2 small sets; adjust after the first log lines
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --gpus=a100:1                 # any GPU works: evaluation runs in fp32
#SBATCH --output=logs/rupture_eval_ext_%j.out

# 1) builds per-patch label files for Bo external and CMHA (same no/yes format,
#    ambiguous multi-aneurysm ruptured cases left blank), 2) scores EVERY finished
#    model (runs_rupture/cls/*/seed*, runs_rupture/probes/*) on both sets.
# One job, sequential. Re-submitting skips models that already have predictions
# (add --overwrite to the python call to redo them). Then run collect_rupture_results.py.
#
# CT-FM probes rebuild the CT-FM architecture via lighter_zoo; if compute nodes have no
# internet, make sure the weights are already in the Hugging Face cache (see probes script).

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

 
BO_EXT="/scratch/cs/medai/ratheeh1/bo_data_o/external"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"
ROOT="runs_rupture"
 
python ia_stability/eval_external_rupture.py --root "$ROOT" --num_workers 8 \
  --external "boext=$BO_EXT/patches_05_32=$BO_EXT/labels_with_rupture.csv" \
  --external "cmha=$CMHA/patches_05_32=$CMHA/statistical_results/labels_with_rupture.csv" \
  --external "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv" \
  --external "ru_sacc=$RU/patches_05_32=$RU/labels_saccular.csv"