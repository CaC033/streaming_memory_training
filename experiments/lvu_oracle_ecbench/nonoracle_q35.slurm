#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-h100,gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --exclude=spartan-gpgpu098
#SBATCH --requeue
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/q35_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/logs/q35_%A_%a.err
module purge; module load Anaconda3/2024.02-1; export CONDA_ENVS_PATH=/data/gpfs/projects/punim2888/anaconda3/envs; export CONDA_PKGS_DIR=/data/gpfs/projects/punim2888/anaconda3/pkgs; eval "$(conda shell.bash hook)"; conda activate /data/gpfs/projects/punim2888/anaconda3/envs/videoGen
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib:$PYTHONPATH
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench
SMOKE=${SMOKE:-}
python run_nonoracle_q35.py --qfile data/ec_count_q.jsonl --qids data/pilot22_qids.json --shard ${SLURM_ARRAY_TASK_ID:-0} --nshards ${NSHARDS:-1} --out results/nonoracle_q35 --model /data/gpfs/projects/punim2888/models/Qwen3.5-35B-A3B --frames data/frames1fps $SMOKE

