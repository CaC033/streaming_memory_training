#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:50:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/unfsmoke_%a_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/unfsmoke_%a_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
V=$(cat data/lvb_unfreeze_smoke_video.txt)
D=results/lvb_unfreeze_smoke
mkdir -p $D
# 1) reference: ovo_stream6 store A on the same single video (seed index 0 in both scripts)
$PY ovo_stream6.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --cond store --score use --buckets 0 --M 8192 --videos=$V --out $D/s6_smoke.jsonl
# 2) ovo_stream9: frozen (logged) + age + decay
$PY ovo_stream9.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --halflife 300 --videos=$V --logvids data/lvb_unfreeze_smoke_video.txt --out $D/p0_smoke.jsonl
# 3) gate: frozen logits must equal ovo_stream6 main logits exactly
$PY - <<'EOF'
import json
D='results/lvb_unfreeze_smoke'
a={r['id']:r['logits'] for r in map(json.loads, open(f'{D}/s6_smoke.jsonl')) if r.get('kind')=='q' and r['reading']=='main'}
b={}
for r in map(json.loads, open(f'{D}/p0_smoke.jsonl')):
    if r.get('kind')=='q': b.setdefault(r['reading'],{})[r['id']]=r['logits']
f=b.get('frozen',{}); same=sum(a[i]==f.get(i) for i in a)
print('GATE frozen==stream6 main: %d / %d identical' % (same, len(a)))
for v in ('age','decay'): print(v, 'differs from frozen on', sum(b[v][i]!=f[i] for i in f), 'of', len(f))
for r in map(json.loads, open(f'{D}/p0_smoke.jsonl')):
    if r.get('kind')=='video': print({k:r[k] for k in ('variant','sec_stream','sec_per_chunk','mem_GB','gpu','rng_end','store_age_q','store_frac_last600','keepvc')})
EOF
$PY analyze_unfreeze.py $D 2>&1 | tail -30
