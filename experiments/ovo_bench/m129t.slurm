#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r129/logs/%x_%j.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-2B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=${PYBIN:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}; [ -n "$NOPP" ] && unset PYTHONPATH
nvidia-smi --query-gpu=name --format=csv,noheader
echo "START $(date +%s)"
eval "$PY m129.py --mode eval --limit 3 --loras tnew=results/r129/smoke/final.pt,told=results/r126/L/final.pt" && eval "$PY m129f.py --smoke 3 --loras N=results/r129/smoke/final.pt,O=results/r126/L/final.pt --outdir results/r129/smoke/full"
echo "END $(date +%s)"
