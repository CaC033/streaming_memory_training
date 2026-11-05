#!/bin/bash
#SBATCH --job-name=lvuo_no
#SBATCH --account=punim2888
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:50:00
#SBATCH --exclude=spartan-gpgpu098
#SBATCH --array=0-3
#SBATCH --output=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/no_%a_%j.out
#SBATCH --error=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/no_%a_%j.err
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/streamttt
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
nvidia-smi --query-gpu=name,memory.total --format=csv
python run_nonoracle.py --qfile data/ec_count_q.jsonl --qids data/pilot22_qids.json --shard $SLURM_ARRAY_TASK_ID --nshards 4 --out results/nonoracle_v1 --model /data/gpfs/projects/punim2888/models/Qwen3-VL-8B-Instruct --videos data/videos_raw

