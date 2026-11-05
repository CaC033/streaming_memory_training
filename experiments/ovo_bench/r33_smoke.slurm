#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r33_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r33_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# ovo-33 smoke: 2 videos x first 10 events (exercises ring donor + deferred shuffled pass)
$PY pred_ledger33.py --videos=-hgaSElC3wU,28CIeC8cZks --nev 10 --check 1 --outdir results/r33_smoke/pred
