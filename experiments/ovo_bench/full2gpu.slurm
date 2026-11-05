#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/full2gpu_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/full2gpu_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MEMC_DEVMAP=balanced
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# check: 2-GPU full KV on a short video must match the single-GPU ovo-03 result
$PY ovo_stream6b.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond full --videos 2sriHX3PbXw --out results/full2gpu_smoke/full.jsonl || echo FAIL smoke
$PY ovo_stream6b.py --qfile data/lvb_full_stream.jsonl --vidfile data/lvb_qwx_video.txt --prompt ours --align end --M 8192 --cond full --part 0 --nparts 1 --out results/lvb_topup/full_use_b0_M8192_qwx.jsonl || echo FAIL qwx
