#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 32
#SBATCH --mem=80G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p78fix_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p78fix_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NPROC=32
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
cp results/r78/an78_out.txt results/r78/an78_out_v1_mlp_zero_init.txt
$PY p78.py mlpfix results/r78/feat results/r78 && $PY p78.py an results/r78/feat results/r78
