#!/bin/bash
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:50:00
#SBATCH --requeue
#SBATCH -o logs/m83_smoke_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export HF_HUB_OFFLINE=1 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton DECORD_EOF_RETRY_MAX=40960
PY=/home/ydai18395/envs/wemm/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY m83.py --smoke 2 --outdir results/r83_smoke/fast
$PY m83.py --smoke 2 --outdir results/r83_smoke/slow --slowpath 1
$PY m83.py --smoke 2 --outdir results/r83_smoke/noexp --noexpand 1
echo SMOKE_DONE

