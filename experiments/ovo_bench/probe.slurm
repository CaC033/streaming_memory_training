#!/bin/bash
#SBATCH --job-name=ovo_probe
#SBATCH --partition=interactive
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/probe_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/probe_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
python probe_videos.py
