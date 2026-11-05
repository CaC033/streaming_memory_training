#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s
#SBATCH --requeue
#SBATCH --array=0-4
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r25_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r25_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# ovo-25: first 20 videos of data/lvb_stateswap_videos.txt (as ovo-09), 5 parts balanced by chunks; per-video output files resume
P=${SLURM_ARRAY_TASK_ID:?submit with --array=0-4}
$PY ovo_stream25.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --attr 1 \
    --vidfile data/lvb_stateswap_videos.txt --nvid 20 --part $P --nparts 5 --outdir results/r25
