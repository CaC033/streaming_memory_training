#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/lvbsmoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/lvbsmoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
$PY ovo_stream3.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond window --videos 2sriHX3PbXw,cWEnogdsW78 --out results/lvb_smoke/window.jsonl || echo FAIL window
$PY ovo_stream3.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond deltas --buckets 4 --videos 2sriHX3PbXw,cWEnogdsW78 --out results/lvb_smoke/deltas.jsonl || echo FAIL deltas
$PY ovo_stream3.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond store --videos 2sriHX3PbXw,cWEnogdsW78 --out results/lvb_smoke/store.jsonl || echo FAIL store
$PY ovo_stream3.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond full --videos 2sriHX3PbXw,cWEnogdsW78 --out results/lvb_smoke/full.jsonl || echo FAIL full
