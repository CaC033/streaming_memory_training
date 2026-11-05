#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rec13_%a_%A.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rec13_%a_%A.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
L=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" tasks_sem.txt); set -- $L
VF=""; [ "$2" != none ] && VF="--vidfile $2"
mkdir -p results/lvb_rec13
$PY ovo_stream13r.py --qfile $1 $VF --prompt ours --align end --M 8192 --cond store --score use --part $3 --nparts $4 --skip_boost 1 --recdir lvb_notes_old/rec --reccap lvb_cap --reads rec_multi,rec_multi_m,rec_multi_other_m,rec_unifill_m --out results/lvb_rec13/rec_store_use_M8192_$6.jsonl

