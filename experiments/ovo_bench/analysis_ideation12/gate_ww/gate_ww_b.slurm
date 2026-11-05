#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH -J gate_ww_b
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/gate_ww/gate_whatwhen_b.log
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/analysis_ideation12/gate_ww
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python3 -u gate_whatwhen_b.py > gate_whatwhen_b.out 2>&1
