#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=03:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/s17c_%a_%A.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/s17c_%a_%A.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p results/lvb_s17
$PY ovo_stream17.py --qfile data/lvb_full_stream.jsonl --part $SLURM_ARRAY_TASK_ID --nparts 12 --prompt ours --align end --cond store --score use --skip_boost 1 --zthr 1.5 --wmax 120 --M $MM --write 0 --insdir lvb_s17c_unused/rec --out results/lvb_s17/storeA_M${MM}_p$SLURM_ARRAY_TASK_ID.jsonl
