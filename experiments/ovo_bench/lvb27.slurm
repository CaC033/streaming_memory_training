#!/bin/bash
#SBATCH --job-name=lvb27
#SBATCH --partition=interactive
#SBATCH --account=punim2888
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/lvb27_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/lvb27_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
for w in 0 1 2 3; do python3 ext_only.py data/lvb_missing27_entries.json $w 4 & done; wait
ls data/videos_raw/*.mp4 | wc -l; du -sh data/videos_raw
