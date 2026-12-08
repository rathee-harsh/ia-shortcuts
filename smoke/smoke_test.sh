#!/usr/bin/env bash
# End-to-end smoke test of the container on synthetic data (minutes, not hours).
# Run from the code folder (where train_cnn.py and cnn_utils/ are):
#
#   SIF=/path/env.sif bash smoke/smoke_test.sh            # with container
#   SIF=/path/env.sif OFFLINE=1 bash smoke/smoke_test.sh  # also cut the network, as in SECDATA
#   SIF= bash smoke/smoke_test.sh                         # without (plain python)
#
# On Triton submit it as a GPU job with smoke/triton_smoke.sh.
# Passing = every step prints OK. Numbers are meaningless; this only checks that the
# environment, imports, GPU, file formats and script interfaces all work together.
set -u
SIF=${SIF-env.sif}
OUT=${OUT:-smoke_out}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -n "$SIF" ]; then
  # as in SECDATA: no home directory, only the working folder (and /nfs there) visible
  FLAGS="--nv --no-home -B $PWD --pwd $PWD"
  [ -d /nfs ] && FLAGS="$FLAGS -B /nfs"
  [ "${OFFLINE:-0}" = 1 ] && FLAGS="$FLAGS --net --network none"
  if ! command -v apptainer >/dev/null && ! command -v singularity >/dev/null; then
    module load apptainer 2>/dev/null || module load singularity 2>/dev/null || true
  fi
  APP=apptainer; command -v apptainer >/dev/null || APP=singularity
  command -v $APP >/dev/null || { echo "ERROR: neither apptainer nor singularity found"; exit 1; }
  RUN="$APP exec $FLAGS $SIF python"                                        # ia env
  RUN_RAD="$APP exec $FLAGS $SIF /opt/conda/envs/radiomics/bin/python"      # radiomics env
else
  RUN="python"; RUN_RAD=${RAD_PYTHON:-python}   # without container: RAD_PYTHON=<radiomics env python>
fi
export MPLBACKEND=Agg MPLCONFIGDIR=$PWD/$OUT/.mpl     # --no-home: matplotlib needs a writable dir
mkdir -p "$OUT/.mpl"
PASS=(); FAIL=()
step() {                       # step <name> <command...>
  local name=$1; shift
  echo -e "\n===== $name"; echo "+ $*"
  if "$@" > "$OUT/$name.log" 2>&1; then PASS+=("$name"); echo "OK"; tail -n 3 "$OUT/$name.log"
  else FAIL+=("$name"); echo "FAILED (last lines of $OUT/$name.log):"; tail -n 15 "$OUT/$name.log"; fi
}

step 00_env $RUN -c "
import sys
print('python:', sys.executable)   # should be inside the conda env, e.g. /opt/conda/envs/app/bin/python
import torch, monai, numpy, scipy, SimpleITK, skimage, sklearn, pandas, matplotlib
print(sys.version.split()[0], 'torch', torch.__version__, 'monai', monai.__version__)
print('cuda available:', torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '(CPU only)')
import cnn_utils.cli, cnn_utils.data, cnn_utils.model, cnn_utils.augment, train_cnn"

step 00_env_radiomics $RUN_RAD -c "
import sys, numpy, radiomics, SimpleITK, pandas
print(sys.executable, 'numpy', numpy.__version__, 'pyradiomics', radiomics.__version__)"

step 01_generate $RUN "$HERE/make_synthetic_secdata.py" --out "$OUT/synth" --n_cases 16 --dicom
step 02_inspect  $RUN inspect_format.py "$OUT/synth/project" --n 1
step 03_patches  $RUN extract_patches.py --ct_dir "$OUT/synth/project/data_selected" \
                 --out "$OUT/patches" --ts_every 3   # 3: Ts gets both classes
step 04_patches_point $RUN extract_patches.py --ct_dir "$OUT/synth/project/CT_data_nrrd_3003" \
                 --out "$OUT/patches_point" --use_points --seg_dir /nonexistent
# join the case labels onto the patch ids (Tr/Ts prefix) in the column the scripts read;
# unstable -> yes. Replace with the real join on labels.py.
step 04b_labels $RUN -c "
import csv
lab = {r['id']: r['label'] for r in csv.DictReader(open('$OUT/synth/project/labels.csv'))}
rows = [{'id': r['id'], 'ruptured': 'yes' if lab[r['id'][2:]] == 'unstable' else 'no'}
        for r in csv.DictReader(open('$OUT/patches/patches.csv'))]
w = csv.DictWriter(open('$OUT/patches/labels.csv', 'w', newline=''), ['id', 'ruptured'])
w.writeheader(); w.writerows(rows); print(len(rows), 'labelled patches')"

P=$OUT/patches; L=$OUT/patches/labels.csv; R=$OUT/runs
# Same flags as the thesis training script (COMMON + SCRATCH), only shorter / smaller
COMMON=(
  --data_dir "$P" --labels_csv "$L" --id_column id
  --target_column ruptured --task classification --num_classes 2
  --class_names no,yes --positive_class yes
  --class_weight balanced --cls_checkpoint_metric auroc
  --val_prefix Ts
  --head_type linear --pool_type avg --patch_size_vox 64
  --augmentations flip affine_rigid noise smooth --translate_vox 8
  --epochs 2 --early_stopping_patience 20 --batch_size 4
  --weight_decay 1e-2 --num_workers 2 --amp_dtype none --seed 1
)
SCRATCH=(--model_type scratch --channels 32,64,64,64 --strides 2,2,2,2 --norm_hu_min 0 --norm_hu_max 600 --lr 1e-4)
SCRATCH_W120=(--model_type scratch --channels 32,64,64,64 --strides 2,2,2,2 --norm_hu_min 120 --norm_hu_max 600 --lr 1e-4)

# image CNN (C_scratch_full), shape CNN (S_scratch), context ablation + blood-blind window
step 05_train_image $RUN train_cnn.py "${COMMON[@]}" "${SCRATCH[@]}" --output_dir "$R/cls/C_img/seed1"
step 06_train_shape $RUN train_cnn.py "${COMMON[@]}" "${SCRATCH[@]}" \
  --mask_injection mask_only --mask_suffix _mask --output_dir "$R/cls/S_shape/seed1"
step 06b_train_keep $RUN train_cnn.py "${COMMON[@]}" "${SCRATCH_W120[@]}" \
  --context_ablation keep --context_radius_mm 2 --output_dir "$R/cls/C_keep_r2_w120/seed1"
step 06c_train_hide $RUN train_cnn.py "${COMMON[@]}" "${SCRATCH[@]}" \
  --context_ablation hide --context_radius_mm 0 --context_region sphere --output_dir "$R/cls/C_hidesphere/seed1"

step 07_eval_external $RUN eval_external_rupture.py --root "$R" --external "synthext=$P=$L"
step 08_gradcam  $RUN gradcam_rupture.py --root "$R" --configs C_img --set "synth=$P=$L" \
                 --id_prefix Ts --method gradcam --n_png 2 --out_dir "$OUT/gradcam"
step 09_radiomics $RUN_RAD radiomics_features.py --set "internal=$P=$L" --set "synthext=$P=$L" \
                 --window 0,600 --workers 2 --out_dir "$OUT/radiomics"
step 10_rad_baseline $RUN radiomics_baseline.py --internal "$OUT/radiomics/internal_radiomics.csv" \
                 --external "synthext=$OUT/radiomics/synthext_radiomics.csv" \
                 --models rad_shape_lr rad_all_lr --out_root "$R/handcrafted"
step 11_stats    $RUN collect_rupture_stats.py --root "$R" --out_dir "$OUT/stats" --n_boot 50 \
                 --no_default_comparisons

echo -e "\n===== SUMMARY\nOK:     ${PASS[*]:-}\nFAILED: ${FAIL[*]:-none}"
[ ${#FAIL[@]} -eq 0 ]