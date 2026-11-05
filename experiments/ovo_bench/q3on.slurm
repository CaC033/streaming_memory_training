#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-h100,gpu-a100-short,gpu-a100-preempt
#SBATCH --gres=gpu:2
#SBATCH -c 8
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH --array=0-7
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/q3on_%a_%A.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/q3on_%a_%A.err
export Q3O_GPUS=2 DECORD_EOF_RETRY_MAX=40960 TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p results/q3on
A=$((SLURM_ARRAY_TASK_ID / 4)); P=$((SLURM_ARRAY_TASK_ID % 4))
$PY lvb_q3o_native.py --part $P --nparts 4 --audio $A --out results/q3on/a${A}_p${P}.jsonl
