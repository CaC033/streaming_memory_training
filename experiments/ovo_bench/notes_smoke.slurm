#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-l40s,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/notes_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/notes_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
VIDS=$($PY -c "import json;V=sorted({json.loads(l)['video_rel'] for l in open('data/lvb_full_stream.jsonl')});print(','.join(V[10:13]))")
VA=$($PY -c "import json;V=sorted({json.loads(l)['video_rel'] for l in open('data/lvb_full_stream.jsonl')});print(','.join(V[10:12]))")
echo "videos $VIDS"
$PY lvb_notes.py --phase build --videos="$VIDS" --max_caps 100 --out results/lvb_notes_smoke && \
$PY lvb_notes.py --phase answer --videos="$VA" --out results/lvb_notes_smoke

