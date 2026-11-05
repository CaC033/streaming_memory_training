#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire,cascade
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH -J prem_d2
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation14/premise_d2.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation14
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python3
$PY -u premise_d2_a.py > premise_d2_a.out 2>&1
$PY -u premise_d2_b.py > premise_d2_b.out 2>&1

