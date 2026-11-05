#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=110G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc37_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc37_%A_%a.err
export Q3O_GPUS=1 DECORD_EOF_RETRY_MAX=40960 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
nvidia-smi --query-gpu=name --format=csv,noheader
P=${SLURM_ARRAY_TASK_ID:-0}
eval "/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python rc37_audio.py --plan results/r37/plan37.json --audiodir results/r37/audio $ARGS"
