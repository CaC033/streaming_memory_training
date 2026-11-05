#!/bin/bash
#SBATCH --job-name=lvuo_toy
#SBATCH --account=punim2888
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --exclude=spartan-gpgpu098
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/toy_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/toy_%j.err
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
nvidia-smi --query-gpu=name,memory.total --format=csv
python run_oracle.py --qfile data/ec_count_q.jsonl --qids data/toy_qids.json --out results/toy_v2 --model /data/gpfs/projects/punim2888/models/Qwen3-VL-8B-Instruct --videos data/videos_raw

