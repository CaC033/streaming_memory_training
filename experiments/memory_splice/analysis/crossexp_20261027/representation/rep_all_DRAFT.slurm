#!/bin/bash
# DRAFT — DO NOT SUBMIT before second-agent review (DESIGN.md 6.3). Run from memory_splice/.
#SBATCH --job-name=rep_all
#SBATCH -p gpu-h100,gpu-a100,gpu-a100-short,gpu-a100-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --array=0-9
#SBATCH -o logs/rep_all_%A_%a.out
source /data/gpfs/projects/punim2888/anaconda3/etc/profile.d/conda.sh; conda activate videoGen
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
PART=$SLURM_ARRAY_TASK_ID NPARTS=10 OUT=results/rep_all/p$SLURM_ARRAY_TASK_ID.jsonl python analysis/crossexp_20261027/representation/rep_all_DRAFT.py
