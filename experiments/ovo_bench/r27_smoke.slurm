#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r27smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r27smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
V=$(head -1 data/lvb_unfreeze_smoke_video.txt)
$PY ovo_stream27.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --cond store --score use --buckets 0 --M 16384 --qreads 0 --videos $V --out results/r27_smoke/q0.jsonl
$PY ovo_stream27.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --cond store --score use --buckets 0 --M 16384 --qreads 1 --videos $V --out results/r27_smoke/q1.jsonl
