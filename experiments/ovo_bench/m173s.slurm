#!/bin/bash
# ovo-173 / T018: salience-weighted votes on Qwen3.5-9B, 5 streams per video in one job, full LVBench. Smoke: shortest video, seq checks + batch vs seq.
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r173/logs/m173s_%j.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Path overrides as m161.slurm: SMT_ROOT, MEMC_MODEL, SMT_PY, SMT_PYTHONPATH (empty when the env has its own fla); -A / -p / -o to sbatch.
export SMT_ROOT=${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}
export MEMC_MODEL=${MEMC_MODEL:-/data/gpfs/projects/punim2888/models/Qwen3.5-9B}
export PYTHONPATH=${SMT_PYTHONPATH-$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib}
cd $SMT_ROOT/experiments/ovo_bench
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
mkdir -p results/r173/logs
echo "START $(date +%s)"
$PY m173.py --smoke 1 --outdir ${SMOKE_OUT:-results/r173_smoke/lvb}   # SMOKE_OUT: second copy on another queue (2026-12-16)
rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
