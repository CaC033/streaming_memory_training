#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire,cascade
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc37p_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc37p_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python rc37_prep_audio.py --plan results/r37/plan37.json --outdir results/r37/audio
