#!/bin/bash
# Dry run of run_secdata.sh on Triton, with dummy patches and COPIES of the real models, before
# moving everything to SECDATA. Checks that every model (8 CNN configs x all seeds, the radiomics
# refits) runs in the container with the network off, and that the outputs are complete.
# Nothing in runs_rupture/ is changed: everything happens under test_run/.
#
# From the project folder (env.sif, *.py, cnn_utils/, smoke/, runs_rupture/):
#   mkdir -p logs && sbatch test_triton.sh
#SBATCH --job-name=secdata_dryrun
#SBATCH --time=01:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=logs/secdata_dryrun_%j.out
set -eu
T=test_run
SIF=${SIF:-$PWD/env.sif}
rm -rf "$T" && mkdir -p "$T/runs_rupture" "$T/data"
APP=apptainer; command -v apptainer >/dev/null || APP=singularity
RUN="$APP exec --nv --no-home -B $PWD --pwd $PWD --net --network none $SIF python"

echo "== copying models (CNN: config.json, best_model.pt, *.json; radiomics: model.json) and Bo radiomics CSVs"
(cd runs_rupture && find cls \( -name best_model.pt -o -name '*.json' \) -not -path '*/eval/*' \
   | tar -cf - -T -) | (cd "$T/runs_rupture" && tar -xf -)
cp -r runs_rupture/radiomics runs_rupture/radiomics120 "$T/runs_rupture/"
for d in runs_rupture/handcrafted_*; do mkdir -p "$T/$d"; cp "$d/model.json" "$T/$d/"; done
N_RUNS=$(find "$T/runs_rupture/cls" -name best_model.pt | wc -l)
echo "   $N_RUNS CNN runs: $(ls "$T/runs_rupture/cls" | tr '\n' ' ')"

echo "== dummy data: data/patches_05_32/<case>.npy + _mask.npy, data/labels.csv (id, ruptured yes/no)"
$RUN smoke/make_synthetic_secdata.py --out "$T/synth" --n_cases 12 > /dev/null
$RUN extract_patches.py --ct_dir "$T/synth/project/data_selected" --out "$T/data/patches_05_32" | tail -n 1
$RUN -c "
import csv
lab = {r['id']: r['label'] for r in csv.DictReader(open('$T/synth/project/labels.csv'))}
ids = [r['id'] for r in csv.DictReader(open('$T/data/patches_05_32/patches.csv'))]
with open('$T/data/labels.csv', 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['id', 'ruptured'])
    w.writerows([i, 'yes' if lab[i] == 'unstable' else 'no'] for i in ids)
print(len(ids), 'labelled dummy cases')"
rm "$T/data/patches_05_32/patches.csv"          # real data will only have .npy files

echo "== run_secdata.sh on the dummy data"
SIF=$SIF SET=dummy ROOT=$T/runs_rupture DATA=$T/data RESULTS=$T/results LOGS=$T/logs OFFLINE=1 \
  bash run_secdata.sh

echo -e "\n== completeness check"
$RUN -c "
import glob, os, sys
import pandas as pd
n_cases = len(pd.read_csv('$T/data/labels.csv'))
runs = sorted(os.path.dirname(p) for p in glob.glob('$T/runs_rupture/cls/*/seed*/best_model.pt'))
bad = []
for r in runs:
    p = os.path.join(r, 'eval', 'dummy_predictions.csv')
    if not os.path.exists(p):
        bad.append(f'{r}: no predictions'); continue
    d = pd.read_csv(p)
    if len(d) != n_cases or d['prob_positive'].isna().any():
        bad.append(f'{r}: {len(d)} rows / NaN probabilities')
for m in ['rad_shape_lr', 'rad_all_lr', 'rad_shape_lr_120', 'rad_all_lr_120']:
    p = f'$T/runs_rupture/handcrafted/{m}/eval/dummy_predictions.csv'
    if not os.path.exists(p) or len(pd.read_csv(p)) != n_cases:
        bad.append(f'{m}: predictions missing or incomplete')
cams = glob.glob('$T/results/gradcam*/**/*', recursive=True)
if not cams:
    bad.append('Grad-CAM: no output files')
print(f'CNN runs with complete predictions: {len(runs) - sum(\"cls\" in b for b in bad)}/{len(runs)}')
print(f'Grad-CAM output files: {len(cams)}')
print('\n'.join(bad) if bad else 'ALL MODELS RAN -- ready for SECDATA')
sys.exit(1 if bad else 0)"
echo "(delete $T/ when done: rm -rf $T)"