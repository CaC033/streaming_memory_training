#!/bin/bash
#SBATCH --job-name=r19enc
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/card1/logs/enc_%j.out
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/card1/enc_answers.py
