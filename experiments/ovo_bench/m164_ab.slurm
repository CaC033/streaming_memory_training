#!/bin/bash
# ovo-164 / T006 (2026-12-24, Bryan with Claude): cost of scoring per chunk, 5 LVBench videos, one model per job (M=2B or M=9B).
# Replaces m164_2B.slurm / m164_9B.slurm (old punim2888 paths). gpu-a100-short only: every card there is an A100 80GB PCIe, so 2B and
# 9B times are comparable. Smoke (shortest video) first in the same job; the full run starts only if the smoke exits 0 and wrote its file.
# Submit: sbatch --export=ALL,M=2B m164_ab.slurm ; sbatch --export=ALL,M=9B m164_ab.slurm   (outputs resume per video if the job is cut)
#SBATCH -A punim0478
#SBATCH -p gpu-a100-short
#SBATCH -q publicgpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH -J m164
#SBATCH -o /data/gpfs/projects/punim0478/bryan/smt_dev/experiments/ovo_bench/results/r164/logs/m164_%x_%j.out
set -u
R=/data/gpfs/projects/punim0478/bryan
export SMT_ROOT=$R/smt_dev MEMC_MODEL=$R/T001/models/Qwen3.5-$M PYTHONPATH=
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$R/T001/env/bin/python
cd $SMT_ROOT/experiments/ovo_bench
echo "model $M"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
$PY m164.py --smoke 1 --outdir results/r164_smoke/$M; ec=$?
n=$(ls results/r164_smoke/$M/*.json 2>/dev/null | wc -l)
echo "SMOKE exit $ec files $n"
if [ $ec -ne 0 ] || [ $n -lt 1 ]; then echo "SMOKE FAILED, no full run"; exit 3; fi
$PY m164.py --outdir results/r164/$M
