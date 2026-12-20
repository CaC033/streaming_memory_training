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
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r177/logs/m177_%A_%a.out
# ovo-177: the two-pass reads of ovo-174/175 on a Random store (m177.py --ret rand), Qwen3.5-9B, LVBench full set.
# Full: export ARGS='--ret rand --vset all --part $SLURM_ARRAY_TASK_ID --nparts 16 --outdir results/r177/lvb_full'; sbatch --array=0-15 --export=ALL m177.slurm
# Smoke (score, must equal the m174 smoke): export ARGS='--ret score --smoke 3 --outdir results/r177/smoke_score'; Smoke (rand): export ARGS='--ret rand --smoke 3 --outdir results/r177/smoke_rand'
# Finished videos are skipped, so a preempted part is resubmitted with the same command. Exit code 3 = failed check on a part's first video.
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY m177.py $ARGS"; rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
