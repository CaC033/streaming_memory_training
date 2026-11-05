#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-h100,gpu-a100-short,gpu-a100-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=150G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/q3o_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/q3o_smoke_%j.err
export DECORD_EOF_RETRY_MAX=40960 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
rm -rf results/q3o_smoke
$PY ovo_stream_q3o.py --qfile data/lvb_full_stream.jsonl --videos 2sriHX3PbXw,Va_9Q6ekm60 --prompt ours --align end --M 8192 --score use --skip_boost 1 --write 0 --insdir q3o_smoke/unused --cond store --out results/q3o_smoke/store.jsonl
$PY ovo_stream_q3o.py --qfile data/lvb_full_stream.jsonl --videos 2sriHX3PbXw,Va_9Q6ekm60 --prompt ours --align end --M 8192 --score use --skip_boost 1 --write 0 --insdir q3o_smoke/unused --cond window --out results/q3o_smoke/window.jsonl
echo SMOKE_DONE
