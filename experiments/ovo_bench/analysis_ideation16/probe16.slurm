#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p cascade,sapphire
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/i16probe_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation16
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python probe16.py
