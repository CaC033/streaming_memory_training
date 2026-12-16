#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --qos=publicgpu
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/rg1/logs/%x_%A_%a.out
# gemma-1: Later-Use Memory rule on Gemma 4 E4B (gemma1.py). LVBench runs used m165.slurm with SCRIPT=gemma1.py; this file is the same job for gemma1.py.
# ARGS with commas must go through the environment (sbatch --export splits at commas):
#   export ARGS='--bench videomme --part $SLURM_ARRAY_TASK_ID --nparts 32 --outdir results/rg1/vmme'; sbatch --array=0-31 --export=ALL gemma1.slurm
# The job exits with the script's code (1 = failed check).
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY gemma1.py $ARGS"; rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
