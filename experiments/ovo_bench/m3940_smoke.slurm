#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=150G
#SBATCH --time=00:50:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m3940smoke_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/m3940smoke_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/r39_smoke results/r40_smoke results/r40enc_smoke
$PY mask39.py --smoke 3 --out results/r39_smoke/mask_smoke.jsonl
M38_ENC=1,2,60,80 $PY mech40.py --mode full --qsel data/qsel38_full.json --smoke 4 --out results/r40enc_smoke/full_smoke.jsonl
$PY mech40.py --mode full --qsel data/qsel40_full.json --smoke 2 --smoke_video HfEVEGf1A8Q --out results/r40_smoke/full_smoke.jsonl
