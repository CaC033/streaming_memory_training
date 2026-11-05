#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire,cascade
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r47_prep_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r47_prep_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python r47_prep.py
