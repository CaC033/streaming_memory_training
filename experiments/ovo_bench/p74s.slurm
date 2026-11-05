#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH --time=00:40:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p74s_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p74s_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
$PY probe74.py prep && $PY probe74.py smoke

