#!/bin/bash
# Run the smoke test on a Triton GPU node with the network cut, as in SECDATA.
# From the code folder (train_cnn.py, cnn_utils/, smoke/, env.sif), under $WRKDIR:
#   sbatch smoke/triton_smoke.sh
#SBATCH --job-name=smoke_test
#SBATCH --time=00:05:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=a100:1
#SBATCH --output=logs/smoke_%j.out
SIF=${SIF:-$PWD/env.sif} OFFLINE=${OFFLINE:-1} bash smoke/smoke_test.sh
SIF=${SIF:-$PWD/env.sif} OFFLINE=${OFFLINE:-1} bash smoke/smoke_test.sh
