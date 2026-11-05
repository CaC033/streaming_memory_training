#!/bin/bash
#SBATCH --job-name=lvuo_prep
#SBATCH --partition=sapphire
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-5
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/prep_%A_%a.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/prep_%A_%a.err
module purge; module load Anaconda3/2024.02-1
export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs
export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs
eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
which ffmpeg
python prep_videos.py $SLURM_ARRAY_TASK_ID 6

