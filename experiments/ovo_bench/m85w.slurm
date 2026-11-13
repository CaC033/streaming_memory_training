#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH --time=00:50:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m85w_%a_%A.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton DECORD_EOF_RETRY_MAX=40960
PY=/home/ydai18395/envs/wemm/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
eval "$PY m85w.py $ARGS"
