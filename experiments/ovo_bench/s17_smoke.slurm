#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-h100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/s17_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/s17_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
rm -rf results/lvb_s17_smoke
$PY ovo_stream17.py --qfile data/lvb_full_stream.jsonl --videos 2sriHX3PbXw,Va_9Q6ekm60 --prompt ours --align end --M 8192 --cond store --score use --skip_boost 1 --moments 4 --zthr 1.5 --wmax 120 --write 0 --insdir lvb_s17_smoke/unused --out results/lvb_s17_smoke/nowrite.jsonl
$PY ovo_stream17.py --qfile data/lvb_full_stream.jsonl --videos 2sriHX3PbXw,Va_9Q6ekm60 --prompt ours --align end --M 8192 --cond store --score use --skip_boost 1 --moments 4 --zthr 1.5 --wmax 120 --write 2 --insdir lvb_s17_smoke/rec --out results/lvb_s17_smoke/s17.jsonl
