#!/bin/bash
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=00:50:00
#SBATCH --requeue
#SBATCH --array=0-7
#SBATCH -o logs/m83_%A_%a.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton DECORD_EOF_RETRY_MAX=40960
PY=/home/ydai18395/envs/wemm/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY m83.py --part $SLURM_ARRAY_TASK_ID --nparts 8 --outdir results/r83

