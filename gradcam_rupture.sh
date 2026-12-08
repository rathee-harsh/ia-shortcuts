#!/bin/bash
#SBATCH --job-name=saliency
#SBATCH --time=00:30:00          # CPU only: reads the saved maps, no models
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --output=logs/saliency_%j.out

# Recompute the Grad-CAM statistics (distance bands + tissue classes, per-case spread)
# from the maps saved by gradcam_rupture.sh (--save_maps). Writes regions.csv, summary.csv,
# tissue.csv, tissue_summary.csv and redraws png/ in runs_rupture/gradcam/<CONFIG>/<set>/.
# Small vessels are excluded with the <id>_vesselness masks: a set where any case lacks one is
# skipped (Bo external needs them generated first).

set -euo pipefail
mkdir -p logs
module load mamba
eval "$(mamba shell hook --shell bash)"
mamba activate "$WRKDIR/envs/vae"

BO="/scratch/cs/medai/ratheeh1/bo_data_o"
CMHA="/scratch/cs/medai/ratheeh1/CMHA_data"
RU="/scratch/cs/medai/ratheeh1/ru_data"

# python ia_stability/gradcam_rupture.py --root runs_rupture \
#   --configs C_scratch_full C_hidesphere \
#   --set "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv" \
#   --out_dir runs_rupture/gradcam --save_maps --vessel_source file --device cpu


# Robustness check of the Grad-CAM analysis with two other saliency methods, same models, same
# layer (-2, 4 mm cells), same statistics (distance bands, tissue classes, PNGs):
#   gradcampp : MONAI GradCAMpp                      -> runs_rupture/gradcam_gradcampp/
#   scorecam  : ScoreCAM3D in gradcam_rupture.py     -> runs_rupture/gradcam_scorecam/
#               (3D port of pytorch-grad-cam's 2D-only ScoreCAM; gives identical weights and
#                maps to the library on 2D inputs)
# Grad-CAM results in runs_rupture/gradcam/ are not touched.
# Later re-analysis without models: add --from_maps --method <m> (as gradcam_from_maps.sh).

for METHOD in gradcam gradcampp scorecam; do
  python ia_stability/gradcam_rupture.py --root runs_rupture --method "$METHOD" \
    --configs C_scratch_full C_hidesphere \
    --set "boext=$BO/external/patches_05_32=$BO/external/labels_with_rupture.csv" \
    --set "cmha=$CMHA/patches_05_32=$CMHA/statistical_results/labels_with_rupture.csv" \
    --set "ru=$RU/patches_05_32=$RU/labels_with_rupture.csv" \
    --out_dir runs_rupture/gradcam --n_png 6 --from_maps --vessel_source file --device cpu
done