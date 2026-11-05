#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 4
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/crossexp_scan_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/crossexp_scan_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/analysis/crossexp_20261027
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python3 scan_results.py
