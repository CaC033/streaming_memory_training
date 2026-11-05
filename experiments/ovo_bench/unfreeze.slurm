#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/unfreeze_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/unfreeze_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# ovo-06: 36 parts over the full LVBench set (1,549 q); each part streams its videos with frozen, age, decay back to back
P=${SLURM_ARRAY_TASK_ID}
$PY ovo_stream9.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --halflife 300 --variants frozen,age,decay \
    --part $P --nparts 36 --logvids data/lvb_unfreeze_logvids.txt --out results/lvb_unfreeze/p$P.jsonl
