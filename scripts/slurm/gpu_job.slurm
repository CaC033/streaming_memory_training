#!/bin/bash
# Template for a forward-only GPU job on Spartan. Copy, rename, fill the <...> fields. All #SBATCH lines before any command.
# --time: 1.5-2x the measured runtime of a comparable job. Preempt partitions cancel after ~66 min: the script must resume.
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=<HH:MM:SS>
#SBATCH --array=0-<NPARTS-1>
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/<dir>/logs/<name>_%a_%A.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/<dir>/logs/<name>_%a_%A.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=/data/gpfs/projects/punim2888/InteractionMEM-TTT
export PYTHONPATH=$ROOT/experiments/lvu_oracle_ecbench/pylib:$ROOT
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader; hostname
cd $ROOT
# example: per-head retention on all of LVBench (ovo-70 setting), 36 parts
$PY scripts/perhead_eval.py --part $SLURM_ARRAY_TASK_ID --nparts <NPARTS> --modes B0,B1 --outdir experiments/<dir>/results/<rNN>
