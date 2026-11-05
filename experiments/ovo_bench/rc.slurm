#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH -c 10
#SBATCH --time=03:00:00
#SBATCH --mem=100G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc_%x_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rc_%x_%A_%a.err
# usage: sbatch -J <name> --array=0-(N-1) --export=ALL,SCRIPT=rc35.py,ARGS="--out ... --nparts N" rc.slurm   (part = array index)
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
export TMPDIR=${TMPDIR:-/tmp}
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
P=${SLURM_ARRAY_TASK_ID:-0}
OUT=$(echo "$ARGS" | sed "s/@P@/$P/g")
nvidia-smi --query-gpu=name --format=csv,noheader
/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/$SCRIPT $OUT --part $P
rm -rf $TMPDIR/rc_${SLURM_JOB_ID}_* 2>/dev/null
