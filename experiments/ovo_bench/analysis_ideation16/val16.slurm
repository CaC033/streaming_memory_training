#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/i16val_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation16
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python val16.py
