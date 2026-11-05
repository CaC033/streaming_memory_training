#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=100G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc36_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc36_%A_%a.err
export DECORD_EOF_RETRY_MAX=40960 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
nvidia-smi --query-gpu=name --format=csv,noheader
P=${SLURM_ARRAY_TASK_ID:-0}
eval "/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python rc36_qcap.py --plan results/r36/plan36.json $ARGS"
