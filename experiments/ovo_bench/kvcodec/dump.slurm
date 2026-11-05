#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/kvdump_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/kvdump_%j.err
# usage: sbatch --export=ALL,VIDS=<v1:v2:...>,OUTD=results/lvb_kvcodec kvcodec/dump.slurm   (run from ovo_bench/)
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
VIDS=${VIDS//:/,}
# seed index = position of each video in its ovo-03 part list (lvb_main, ovo_stream3, 6 parts), so the store matches ovo-03
$PY kvcodec/dump_kv.py --videos="$VIDS" --seed_index="$(cat kvcodec/seed_index.txt)" --outdir $OUTD
