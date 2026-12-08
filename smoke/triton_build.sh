#!/bin/bash
# Build env.sif on Triton (no sudo needed there). From the folder with conda.def,
# environment_ia.yml and environment_radiomics.yml, under $WRKDIR:   sbatch smoke/triton_build.sh
#SBATCH --job-name=build_sif
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --output=build_sif_%j.log
set -e
# keep the build cache and temp files out of the small home quota
export APPTAINER_CACHEDIR=$WRKDIR/apptainer_cache
export APPTAINER_TMPDIR=${TMPDIR:-$WRKDIR/apptainer_tmp}
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR"
DEF=${DEF:-conda.def}
apptainer build --force env.sif "$DEF"
ls -lh env.sif
apptainer exec env.sif python -c "import sys, torch; print(sys.executable, torch.__version__, 'cuda', torch.version.cuda)"
apptainer exec env.sif /opt/conda/envs/radiomics/bin/python -c "import radiomics, numpy; print('radiomics', radiomics.__version__, 'numpy', numpy.__version__)"
