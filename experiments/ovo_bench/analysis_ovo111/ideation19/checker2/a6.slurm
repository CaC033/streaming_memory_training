#!/bin/bash
#SBATCH --job-name=c2a6
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2/a6_out.txt
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker2/a6_f6.py
