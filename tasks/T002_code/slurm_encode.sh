#!/bin/bash
# WeMM segment encoding (encode_segments.py), one array task per part. Edit the #SBATCH lines for your cluster; submit from this directory:
#   sbatch --array=0-15 slurm_encode.sh          (16 parts; each part encodes the streams p::16 whose tile file is missing)
# Measured on Spartan (ovo-104/125): about 0.034 GPU-s per video second, i.e. ~1 s per 30-s segment, + ~1 min model load per task.
#SBATCH -J t002enc
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=40G
#SBATCH --time=00:50:00
#SBATCH -o logs/%x_%A_%a.out
set -e
: "${WEMM_PATH:?set WEMM_PATH}"; : "${T002_DATA:?set T002_DATA}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PYBIN:-python}; NP=${NPARTS:-16}
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"; mkdir -p logs
nvidia-smi --query-gpu=name --format=csv,noheader
$PY encode_segments.py --part ${SLURM_ARRAY_TASK_ID:-0} --nparts $NP
