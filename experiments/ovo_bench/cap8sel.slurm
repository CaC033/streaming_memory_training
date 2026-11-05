#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --requeue
#SBATCH --array=0-39
#SBATCH --time=01:20:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/cap8sel_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/cap8sel_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
# ovo-10: all 103 LVBench videos (1,549 q), 40 parts balanced by chunks; A, C, X back to back per video; per-video output files resume
P=${SLURM_ARRAY_TASK_ID:?submit with --array=0-39}
$PY ovo_stream12.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --variants A,C,X \
    --vidfile data/lvb_cap8_videos.txt --part $P --nparts 40 --outdir results/lvb_cap8sel
