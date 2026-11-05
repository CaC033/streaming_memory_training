#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire,cascade
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/ovo31ana_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/ovo31ana_%j.err
# usage (from ovo_bench/): sbatch ovo31_analyze.slurm   (FEAT/OUT overridable via --export)
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
$PY analyze_ovo31.py --feat ${FEAT:-results/r31/feat} --out ${OUT:-results/r31}
