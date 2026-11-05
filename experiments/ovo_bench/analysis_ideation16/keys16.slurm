#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p interactive,cascade,sapphire
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/keys16_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/keys16_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python analysis_ideation16/keys16.py
echo JOB_DONE

