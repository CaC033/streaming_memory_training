#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p deeplearn
#SBATCH --qos=gpgpudeeplearn
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/bfwrite_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/bfwrite_%j.err
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib:$PYTHONPATH HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
python bf_write.py --model $M --out results/bf_write --check || exit 1
python bf_write.py --model $M --out results/bf_write
