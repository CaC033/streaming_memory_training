#!/bin/bash
#SBATCH -p sapphire,cascade
#SBATCH -A punim2888
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker1/f5b_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/checker1
export OMP_NUM_THREADS=8
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python f5b.py
