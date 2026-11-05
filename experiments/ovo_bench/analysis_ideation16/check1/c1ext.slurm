#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/c1ext_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation16/check1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python c1ext.py
