#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 32
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/c1k2_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation16/check1
export OMP_NUM_THREADS=32 MKL_NUM_THREADS=32
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python k2scan.py
