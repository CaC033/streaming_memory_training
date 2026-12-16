#!/bin/bash
# ovo-161 / T003 with end-of-video snapshots (m161k.py, 2026-12-16): Qwen3.5-9B main-table rows in one job (Later-Use Memory, Random, Recent, DeltaS + other-video read), full LVBench.
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=03:30:00
#SBATCH --array=0-31
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r161/logs/m161k_%a_%A.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Paths can be overridden for another Spartan project (2026-12-11, as m162.slurm): SMT_ROOT (repo checkout), MEMC_MODEL, SMT_PY,
# SMT_PYTHONPATH (set it empty when the env has fla 0.5.2 installed); also pass -A <project> -p <partitions> -o <log path> to sbatch.
# With nothing set, everything is as before (punim2888).
export SMT_ROOT=${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}
export MEMC_MODEL=${MEMC_MODEL:-/data/gpfs/projects/punim2888/models/Qwen3.5-9B}
export PYTHONPATH=${SMT_PYTHONPATH-$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib}
cd $SMT_ROOT/experiments/ovo_bench
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
mkdir -p results/r161/logs
echo "START $(date +%s)"
$PY m161k.py --part $SLURM_ARRAY_TASK_ID --nparts 32
rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc   # a failed check (exit 3) must fail the job, or afterok is met (smoke 36627571)
