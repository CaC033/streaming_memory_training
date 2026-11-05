#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-h100,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=02:00:00
#SBATCH --mem=100G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/rtd_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/rtd_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
# one job runs all configurations for one part (sequentially; model loaded per config)
for cfg in "base cosine runs/r_cosine/ckpt.pt" "sem cosine runs/c6_sem/ckpt.pt" "time time runs/c6_time/ckpt.pt"; do
  set -- $cfg
  for K in 4 2; do $PY route_diag.py --ckpt $3 --route $2 --K $K --out results/route_${1}_K${K}/part$TAGP.jsonl --parts $TAGP --nparts 6; done
done
