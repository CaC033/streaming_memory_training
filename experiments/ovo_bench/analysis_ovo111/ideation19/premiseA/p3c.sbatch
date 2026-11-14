#!/bin/bash
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:20:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseA/p3c_%j.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseA
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p3c.py > t3c_out.txt

