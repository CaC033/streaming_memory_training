#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/semsmoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/semsmoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
rm -rf results/sem_smoke/same6.jsonl results/sem_smoke/same7.jsonl results/sem_smoke/donor_same6.jsonl
$PY ovo_stream6.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond store --score use --videos cWEnogdsW78 --out results/sem_smoke/same6.jsonl || echo FAIL s6
$PY ovo_stream7.py --qfile data/lvb_mcq76_stream.jsonl --prompt ours --align end --M 8192 --cond store --score use --videos cWEnogdsW78 --out results/sem_smoke/same7.jsonl || echo FAIL s7
