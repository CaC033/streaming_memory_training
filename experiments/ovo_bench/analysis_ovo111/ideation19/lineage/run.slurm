#!/bin/bash
#SBATCH --job-name=i19lin
#SBATCH --partition=interactive,sapphire,cascade
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:30:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/lineage/job_%j.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/lineage
export OMP_NUM_THREADS=8
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python p_lineage.py > p_lineage.md 2> p_lineage.err; echo rc $? >> p_lineage.err

