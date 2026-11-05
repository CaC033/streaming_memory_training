#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=05:30:00
#SBATCH --mem=200G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/btr2_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/btr2_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python beacon_train.py --smoke --contrast --out results/beacon2_smoke && /data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python beacon_train.py --contrast --out results/beacon2
