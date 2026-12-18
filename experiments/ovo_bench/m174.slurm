#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --qos=publicgpu
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=02:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r174/logs/m174_%A_%a.out
# ovo-174 (pilot): subtracting the question-independent attention at read time, Qwen3.5-9B, LVBench 20-video subset. Script m174.py.
# The log folder must exist before sbatch: mkdir -p results/r174/logs
# Pilot: export ARGS='--part $SLURM_ARRAY_TASK_ID --nparts 4 --outdir results/r174/lvb20'; sbatch --array=0-3 --export=ALL m174.slurm
# Smoke: export ARGS='--smoke 3 --outdir results/r174/smoke'; sbatch --export=ALL m174.slurm
# Finished videos are skipped, so a preempted part is resubmitted with the same command. Exit code 3 = failed smoke check.
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY m174.py $ARGS"; rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
