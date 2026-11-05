#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:45:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/capsel_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/capsel_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
V=iA_69g87Ilw
D=results/lvb_capsel_smoke/$SLURM_JOB_ID
mkdir -p $D
# 1) reference: ovo_stream6 store A on the same single video (seed index 0 in both scripts), same job / GPU
$PY ovo_stream6.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --cond store --score use --buckets 0 --M 8192 --videos=$V --out $D/s6_smoke.jsonl
# 2) ovo_stream11: A, C, Xnull (caption forward + restore, C scores), Xold, Xhr
$PY ovo_stream11.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --variants A,C,Xnull,Xold,Xhr --videos=$V --outdir $D
# 3) gates
export D
$PY - <<'PYEOF'
import json, os, sys, subprocess
D=os.environ['D']
print('GPU', subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True).stdout.strip())
a={r['id']:r['logits'] for r in map(json.loads, open(f'{D}/s6_smoke.jsonl')) if r.get('kind')=='q' and r['reading']=='main'}
rs=[json.loads(l) for l in open(f'{D}/v/iA_69g87Ilw.jsonl')]
b={}
for r in rs:
    if r['kind']=='q': b.setdefault(r['variant'],{})[r['id']]=r
g1=sum(a[i]==b['A'][i]['logits'] for i in a); print('GATE1 A == ovo_stream6 main logits: %d / %d identical (video has %d questions)' % (g1, len(a), len(b['A'])))
g2=sum(b['Xnull'][i]['logits']==b['C'][i]['logits'] and b['Xnull'][i]['ev_kept']==b['C'][i]['ev_kept'] for i in b['C']); print('GATE2 Xnull == C (logits, ev_kept): %d / %d' % (g2, len(b['C'])))
rng={r['variant']:r['rng_end'] for r in rs if r['kind']=='video'}; print('GATE3 rng_end equal across variants:', len(set(rng.values()))==1, rng)
for x in ('C','Xold','Xhr'): print(x, 'logits differ from A on', sum(b[x][i]['logits']!=b['A'][i]['logits'] for i in b['A']), 'of', len(b['A']), '; preds differ', sum(b[x][i]['pred']!=b['A'][i]['pred'] for i in b['A']))
for r in rs:
    if r['kind']=='video': print({k:r[k] for k in ('variant','sec_stream','sec_per_chunk','sec_attr','n_attr','sec_attr_per_video_s','mem_GB','gpu','rng_end','max_unreleased_pending','n_units','n_unit_incomplete','store_vis_by_decile')})
u=[r for r in rs if r['kind']=='unit']
print('unit rows', len(u), 'example', u[len(u)//2] if u else None)
ok = g1==len(a)==len(b['A']) and g2==len(b['C']) and len(set(rng.values()))==1
print('SMOKE GATES', 'PASS' if ok else 'FAIL')
PYEOF
$PY analyze_capsel.py $D $D/summary.json 2>&1 | tail -70
