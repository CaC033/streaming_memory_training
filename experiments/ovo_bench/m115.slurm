#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH --time=00:50:00
#SBATCH --open-mode=append
#SBATCH -o logs/m115_%x_%j.out

set -euo pipefail
MODE=$1
SIZE=$2
shift 2

ROOT=${PROJECT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}
PROJECT_DIR=$(dirname "$ROOT")
PY=${T001_PYTHON:-"$PROJECT_DIR/anaconda3/envs/videoGen/bin/python"}
export MEMC_MODEL="${MODELS_DIR:-"$PROJECT_DIR/models"}/Qwen3.5-$SIZE"
if [[ -d "$ROOT/experiments/lvu_oracle_ecbench/pylib" ]]; then
    export PYTHONPATH="$ROOT/experiments/lvu_oracle_ecbench/pylib"
fi
export TRITON_CACHE_DIR="/tmp/$SLURM_JOB_ID/triton" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DECORD_EOF_RETRY_MAX=40960
cd "$ROOT/experiments/ovo_bench"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODE" in
    identity)
        test "$SIZE" = 2B
        SMOKE_DIR="results/r115/smoke_identity_$SLURM_JOB_ID"
        "$PY" m100a.py --smoke 3 --outdir "$SMOKE_DIR/archived"
        "$PY" m115a.py --smoke 3 --outdir "$SMOKE_DIR/new"
        "$PY" - "$SMOKE_DIR" <<'PY'
import json
from pathlib import Path
import struct
import sys

root = Path(sys.argv[1])
scores = {}
for variant in ('archived', 'new'):
    file, = (root / variant).glob('*.jsonl')
    records = [json.loads(line) for line in file.read_text().splitlines()]
    video = records[-1]
    assert video['info']['b1']['budget']['over_base_max'] == 0
    entries = video['info']['b1']['entries']
    assert entries == [15386] * 3 + [998] * 3, entries
    scores[variant] = {
        (row['id'], cond): struct.pack('!4d', *row['lg'][cond])
        for row in records[:-1] for cond in ('full', 'b1')
    }
assert scores['new'] and scores['new'] == scores['archived']
print('IDENTICAL: full and B1 scores. B1 budget and entries verified.')
PY
        ;;
    run)
        "$PY" m115a.py "$@"
        ;;
    *)
        echo "Unknown mode: $MODE" >&2
        exit 2
        ;;
esac
