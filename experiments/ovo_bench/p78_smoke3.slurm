#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p78_smoke3_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/p78_smoke3_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 GROUPQ=1 NF=3 NPROC=16
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
$PY p78.py overfit results/r78_smoke3/feat results/r78_smoke3 && $PY p78.py main results/r78_smoke3/feat results/r78_smoke3 && $PY p78.py an results/r78_smoke3/feat results/r78_smoke3
