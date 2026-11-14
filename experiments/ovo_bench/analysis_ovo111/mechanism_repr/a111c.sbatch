#!/bin/bash
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/mechanism_repr/a111c_%j.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/mechanism_repr
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python a111c.py
