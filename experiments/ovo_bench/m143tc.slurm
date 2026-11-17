#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r143/logs/%x_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
echo "START $(date +%s)"
TC_THREADS=4 TC_WORKERS=8 /data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python m143tc.py
echo "END $(date +%s)"
