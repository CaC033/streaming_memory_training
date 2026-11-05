#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/i16bc_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation16
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
$PY teach16.py
$PY sim16.py
echo JOB_DONE
