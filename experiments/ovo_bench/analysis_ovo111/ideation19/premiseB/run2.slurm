#!/bin/bash
#SBATCH --job-name=i19pB2
#SBATCH --partition=interactive,sapphire,cascade
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseB/job_%j.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/premiseB
export OMP_NUM_THREADS=8
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p1b_flat.py > p1b_flat.md 2> p1b_flat.err; echo rc $? >> p1b_flat.err

