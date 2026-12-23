#!/bin/bash
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH -A punim2888
#SBATCH --qos=publicgpu
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/rg3/logs/%x_%A_%a.out
# gemma-3: PR #14 two-pass read on Gemma 4 E4B, Later-Use store and Random store in one job (gemma3r.py). Steps, commands and rules: tasks/T019_gemma_two_pass_read.md.
# Before the first sbatch: mkdir -p results/rg3/logs (SLURM does not create it). Another project: set SMT_ROOT, GEMMA_MODEL, SMT_PY, SMT_VIDEO_DIR and pass -A / -p / -o;
# another cluster also --qos and --exclude. Exit code 1 = a check on the job's first video failed, 3 = some videos of this part are not finished (resubmit the part).
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd ${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}/experiments/ovo_bench || exit 2
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY gemma3r.py $ARGS"; rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
