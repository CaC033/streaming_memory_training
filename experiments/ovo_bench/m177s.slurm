#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s,gpu-l40s-preempt,gpu-a100,gpu-a100-short,gpu-a100-preempt,gpu-h100
#SBATCH --qos=publicgpu
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --exclude=spartan-gpgpu098,spartan-gpgpu177
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r177/logs/m177s_%j.out
# ovo-177 smoke (one job, one GPU): m174 and m177 --ret score on the same 3 questions of the shortest video must give identical letter scores
# (review 177: compare in one job, same GPU); then m177 --ret rand with its own checks. Exit 3 if any part fails.
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-9B
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; hostname; echo "START $(date +%s)"
$PY m174.py --smoke 3 --outdir results/r177/smoke_ref174 || exit 3
$PY m177.py --ret score --smoke 3 --outdir results/r177/smoke_score || exit 3
$PY - <<'PYEOF' || exit 3
import json, glob
a = sorted(glob.glob('results/r177/smoke_ref174/*.jsonl')); b = sorted(glob.glob('results/r177/smoke_score/*.jsonl')); assert len(a) == len(b) == 1, (a, b)
qa = [json.loads(l) for l in open(a[0])]; qb = [json.loads(l) for l in open(b[0])]
la = {r['id']: r['lg'] for r in qa if r['kind'] == 'q'}; lb = {r['id']: r['lg'] for r in qb if r['kind'] == 'q'}
same = la == lb; print('SMOKE_SCORE_EQ_M174', same, len(la), 'questions', flush=True); assert same
PYEOF
$PY m177.py --ret rand --smoke 3 --outdir results/r177/smoke_rand || exit 3
echo "END $(date +%s) rc=0"
