#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rec13_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/rec13_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
# build old-caption multi records for the smoke video and the video OTHER maps it to (both needed), then read
$PY lvb_notes2.py --phase build --videos=2sriHX3PbXw,$OTHERV --capdir lvb_cap --records multi --out results/lvb_notes_old_smoke && \
$PY ovo_stream13r.py --qfile data/lvb_full_stream.jsonl --videos=2sriHX3PbXw --prompt ours --align end --M 8192 --cond store --score use --skip_boost 1 --recdir lvb_notes_old_smoke/rec --reccap lvb_cap --reads rec_multi,rec_multi_m,rec_multi_other_m,rec_unifill_m --out results/lvb_rec13_smoke/smoke.jsonl

