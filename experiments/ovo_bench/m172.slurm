#!/bin/bash
# ovo-172 / T017: salience-weighted votes, logging only (base stream), Qwen3.5-2B, the 20 T009 LVBench videos.
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --array=0-9
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r172/logs/m172_%a_%A.out
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Path overrides as m166.slurm: SMT_ROOT, MEMC_MODEL, SMT_PY, SMT_PYTHONPATH (empty when the env has its own fla); -A / -p / -o to sbatch.
export SMT_ROOT=${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}
export MEMC_MODEL=${MEMC_MODEL:-/data/gpfs/projects/punim2888/models/Qwen3.5-2B}
export PYTHONPATH=${SMT_PYTHONPATH-$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib}
cd $SMT_ROOT/experiments/ovo_bench
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname
mkdir -p results/r172/logs
echo "START $(date +%s)"
$PY m172.py --part $SLURM_ARRAY_TASK_ID --nparts 10
rc=$?
echo "END $(date +%s) rc=$rc"
exit $rc
