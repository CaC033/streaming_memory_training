#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-h100,gpu-a100,gpu-a100-short,gpu-a100-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=01:30:00
#SBATCH --array=0-9
#SBATCH --mem=120G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/boost3_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/boost3_%A_%a.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
export PART=${PART:-$SLURM_ARRAY_TASK_ID} NPARTS=${NPARTS:-10}
export OUT=${OUT:-results/lvb_boost3/p$PART.jsonl}
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python lvb_boost3.py
