#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/ovo31_%A_%a.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/ovo31_%A_%a.err
# usage (from ovo_bench/): sbatch --array=0-N --export=ALL,NP=<nparts>,OUTD=results/r31/feat ovo31_extract.slurm ; smoke: --export=ALL,VIDS=<v>,OUTD=results/r31_smoke/feat,CHECK=1 (no array)
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -n "$VIDS" ]; then
  $PY ovo31_extract.py --videos="$VIDS" --outdir $OUTD --check ${CHECK:-0}
else
  $PY ovo31_extract.py --part ${SLURM_ARRAY_TASK_ID} --nparts $NP --outdir $OUTD
fi
