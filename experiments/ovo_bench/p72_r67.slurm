#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p72r67_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p72r67_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=1
mkdir -p results/r72
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python -u p72.py r67 > results/r72/p72_r67_out.txt 2>&1

