#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:35:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r50_smoke2_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r50_smoke2_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
mkdir -p results/r50_smoke
$PY ovo_stream47.py --nseg 48 --attn 1 --readings a,b --nq 64 --seed 1 --vidjson analysis_ideation12/gate_ww/subset_lostrate.json --seed_index r46_seed_index.json --videos FaV0tIaWWEg --out results/r50_smoke/nq64_s1.jsonl || echo FAIL nq64 s1
$PY ovo_stream47.py --nseg 48 --attn 1 --readings a,b --nq 64 --seed 2 --vidjson analysis_ideation12/gate_ww/subset_lostrate.json --seed_index r46_seed_index.json --videos FaV0tIaWWEg --out results/r50_smoke/nq64_s2.jsonl || echo FAIL nq64 s2
