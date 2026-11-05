#!/bin/bash
# Bit-for-bit check: archived m70.py / ovo_stream4.py vs scripts/perhead_eval.py / stream_eval.py on the shortest LVBench video.
# Assumes the repo is checked out at the project root on Spartan. About 0.5 GPU-h.
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/runs/smoke_equiv/equiv_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/runs/smoke_equiv/equiv_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
O={R}/runs/smoke_equiv; mkdir -p $O; nvidia-smi --query-gpu=name --format=csv,noheader; hostname
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
$PY m70.py --smoke 3 --modes B0,B1 --outdir $O/perhead_old
$PY ovo_stream4.py --cond store --qfile data/lvb_full_stream.jsonl --prompt ours --align end --videos=iA_69g87Ilw --out $O/stream_old/store_smoke.jsonl
$PY ovo_stream4.py --cond deltas --score drift --buckets 4 --qfile data/lvb_full_stream.jsonl --prompt ours --align end --videos=iA_69g87Ilw --out $O/stream_old/deltas_smoke.jsonl
cd /tmp
$PY {R}/scripts/perhead_eval.py --smoke 3 --modes B0,B1 --outdir $O/perhead_new
$PY {R}/scripts/stream_eval.py --cond store --qfile data/lvb_full_stream.jsonl --prompt ours --align end --videos=iA_69g87Ilw --out $O/stream_new/store_smoke.jsonl
$PY {R}/scripts/stream_eval.py --cond deltas --score drift --buckets 4 --qfile data/lvb_full_stream.jsonl --prompt ours --align end --videos=iA_69g87Ilw --out $O/stream_new/deltas_smoke.jsonl
$PY {R}/scripts/smoke/equiv_check.py $O
