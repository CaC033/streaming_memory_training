#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-h100,gpu-l40s,gpu-a100-short,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r21_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r21_smoke_%j.err
export DECORD_EOF_RETRY_MAX=40960 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
rm -rf results/r21_smoke
$PY ovo_stream21.py --qfile data/lvb_full_stream.jsonl --videos 2sriHX3PbXw,Va_9Q6ekm60 --prompt ours --align end --M 8192 --cond store --score use --skip_boost 1 --write 0 --insdir r21_smoke/unused --recload lvb_s18/rec --out results/r21_smoke/lvb.jsonl
$PY ovo_stream21.py --qfile data/ovo_mcq_rtbt.jsonl --videos Ego4D/clips/1945d70d-bb9d-4523-aa31-7cfedb76b6c6.mp4,Ego4D/clips/3341648c-88b4-433a-87ac-1fcc9619a4dc.mp4 --prompt official --align end --M 8192 --cond store --score use --skip_boost 1 --write 0 --no_caps 1 --no_hr 1 --insdir r21_smoke/unused --recload ovo_s19/rec --out results/r21_smoke/ovo.jsonl

echo SMOKE_DONE

