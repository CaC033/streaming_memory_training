#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --time=00:40:00
#SBATCH --mem=120G
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/c4sm_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/logs/c4sm_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
rm -rf runs/c4_smoke_$SLURM_JOB_ID
for R in cosine time; do for M in exact avg; do $PY train_c4.py --out runs/c4_smoke_${SLURM_JOB_ID}_${R}_$M --route $R --merge $M --smoke 6 --accum 100 --workers 2 || exit 1; done; done
$PY eval_c4.py --samples data/interrupt_test.json --ckpt runs/c4_smoke_${SLURM_JOB_ID}_cosine_exact/ckpt.pt --out results/c4_smoke/s_$SLURM_JOB_ID.jsonl --limit 2
echo SMOKE_DONE
