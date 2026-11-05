#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/smoke4_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/smoke4_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
$PY ovo_stream2.py --prompt official --align end --cond deltas --buckets 4 --M 8192 --videos AutoEvalMetaData/308.mp4,OpenEQA/021-hm3d-LT9Jq6dN3Ea.mp4,Ego4D/clips/ab094ea2-9251-4f10-945b-c2ab00c5282e.mp4 --out results/smoke4/deltas.jsonl || echo FAIL deltas
$PY ovo_stream2.py --prompt official --align end --cond store --score drift --buckets 4 --M 8192 --videos AutoEvalMetaData/308.mp4,OpenEQA/021-hm3d-LT9Jq6dN3Ea.mp4,Ego4D/clips/ab094ea2-9251-4f10-945b-c2ab00c5282e.mp4 --out results/smoke4/store_drift.jsonl || echo FAIL store_drift
$PY ovo_stream2.py --prompt official --align end --cond store --M 8192 --videos AutoEvalMetaData/308.mp4,OpenEQA/021-hm3d-LT9Jq6dN3Ea.mp4,Ego4D/clips/ab094ea2-9251-4f10-945b-c2ab00c5282e.mp4 --out results/smoke4/store_use.jsonl || echo FAIL store_use
