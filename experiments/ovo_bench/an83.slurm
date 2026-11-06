#!/bin/bash
#SBATCH -p interactive
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH -o logs/an83_%j.out
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=1
/home/ydai18395/envs/wemm/bin/python an83.py results/r83 > results/r83/an83_out.txt
echo AN_DONE

