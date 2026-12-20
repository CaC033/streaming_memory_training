#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --qos=publicgpu
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r177/logs/m177s2_%j.out
# ovo-177 smoke, second job (2026-12-20): only m177 --ret rand --smoke 3 (its own checks: repeat stream with the same seed bitwise equal,
# stored columns = keys recorded at encoding, random scores in [0,1), and the m174 read checks). The first smoke (m177s.slurm, 37309144)
# showed m177 --ret score = m174 bitwise for the stream, the stored entries and the plain read; its biased reads differed by <= 0.25 logits
# (no answer changed) because the per-second timeline is summed with float32 scatter_add_ on the GPU (accumulation order not fixed), so its
# all-reads-bitwise criterion was too strict.
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; echo "START $(date +%s)"
$PY m177.py --ret rand --smoke 3 --outdir results/r177/smoke_rand || exit 3
echo "END $(date +%s) rc=0"
