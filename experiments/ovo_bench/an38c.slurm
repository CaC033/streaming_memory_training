#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/an38c_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/an38c_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=8
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python an38c.py results/r38 count.jsonl > results/r38/an38c_summary.txt 2>&1
