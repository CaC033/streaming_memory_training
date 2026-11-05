#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
for c in store window random full; do $PY ovo_stream.py --cond $c --M 8192 --videos AutoEvalMetaData/308.mp4,OpenEQA/021-hm3d-LT9Jq6dN3Ea.mp4,Ego4D/clips/ab094ea2-9251-4f10-945b-c2ab00c5282e.mp4 --out results/smoke/$c.jsonl || echo FAIL $c; done
$PY ovo_stream.py --cond store --M 8192 --videos AutoEvalMetaData/308.mp4,OpenEQA/021-hm3d-LT9Jq6dN3Ea.mp4,Ego4D/clips/ab094ea2-9251-4f10-945b-c2ab00c5282e.mp4 --out results/smoke/store.jsonl || echo FAIL store_resume
$PY ovo_recency.py --ids $(python3 -c "import json;v=set('AutoEvalMetaData/308.mp4,OpenEQA/021-hm3d-LT9Jq6dN3Ea.mp4,Ego4D/clips/ab094ea2-9251-4f10-945b-c2ab00c5282e.mp4'.split(','));print(','.join(str(json.loads(l)['id']) for l in open('data/ovo_mcq_rtbt.jsonl') if json.loads(l)['video_rel'] in v))") --out results/smoke/recency.jsonl || echo FAIL recency
