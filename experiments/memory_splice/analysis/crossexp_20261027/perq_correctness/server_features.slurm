#!/bin/bash
#SBATCH --job-name=perq_feat
#SBATCH --partition=sapphire
#SBATCH --time=00:50:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=2
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/analysis/crossexp_20261027/perq_correctness/server_features_%j.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/analysis/crossexp_20261027/perq_correctness
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python3 server_features.py
