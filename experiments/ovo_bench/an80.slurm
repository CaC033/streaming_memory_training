#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/an80_%j.out
export OMP_NUM_THREADS=1
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python an80.py
