#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p sapphire,cascade
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m90_%x_%A.out
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=16
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/home/ydai18395/envs/wemm/bin/python
eval "$PY $SCRIPT $ARGS"
