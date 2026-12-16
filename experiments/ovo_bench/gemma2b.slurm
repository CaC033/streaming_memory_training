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
#SBATCH --time=01:45:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/rg2/logs/%x_%A_%a.out
# gemma-2 full LVBench with two layout streams (gemma2b.py). Same job as gemma2.slurm. Full: export ARGS with --vset all --nparts 35 --outdir results/rg2/lvb_full; sbatch --array=0-34 -J gm2f. Smoke: --part 0 --nparts 10 --maxsec 300 --outdir results/rg2/smoke_b, --time=00:25:00.
# ARGS with commas must go through the environment (sbatch --export splits at commas):
#   pilot: export ARGS="--part \$SLURM_ARRAY_TASK_ID --nparts 7 --outdir results/rg2/lvb20"; sbatch --array=0-6 --export=ALL -J gm2 gemma2.slurm
#   smoke: export ARGS="--part 0 --nparts 10 --maxsec 300 --outdir results/rg2/smoke"; sbatch --time=00:20:00 --export=ALL -J gm2s gemma2.slurm
# After every sbatch: scontrol update JobId=<id> QOS=publicgpu (jobs under 4 h get publicgpu-xshort, which gpu-l40s-preempt refuses).
# The job exits with the script code (1 = a failed check on the first video).
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
echo "START $(date +%s)"
eval "$PY gemma2b.py $ARGS"; rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
