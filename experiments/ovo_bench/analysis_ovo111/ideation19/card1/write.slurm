#!/bin/bash
#SBATCH --job-name=r19bld
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/card1/logs/write_%j.out
P=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ovo111/ideation19/card1
echo '=== write u3'; $P build_rot.py write 0.6 3
echo '=== write u1'; $P build_rot.py write 0.6 1 u1
