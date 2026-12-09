#!/bin/bash -l
#$ -P cs541
#$ -cwd
#$ -j y
#$ -N cpr_pred23
#$ -l gpus=1
#$ -l gpu_c=7.5
#$ -l h_rt=02:30:00
set -eo pipefail
module load miniconda academic-ml/fall-2026
conda activate fall-2026-pyt
export HF_HOME=/projectnb/cs541/students/$USER/.cache/huggingface
export TORCH_HOME=/projectnb/cs541/students/$USER/.cache/torch
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/part1_rgb:${REPO_ROOT}/part4_multimodal_and_final${PYTHONPATH:+:$PYTHONPATH}"
python -Bu "${REPO_ROOT}/part4_multimodal_and_final/predict_epoch23.py" "$@"
