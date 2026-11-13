#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-a100-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:A100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m87_%x_%a_%A.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
VIDS=(gbDR39yIs3Y FaV0tIaWWEg aJI8XTa_DII tH_5YbklevQ 81SbCR6p3Z0)
V=${VIDS[${SLURM_ARRAY_TASK_ID:-0}]}
$PY m87.py --qsel data/qsel51.json --videos $V --outdir results/r87/v
