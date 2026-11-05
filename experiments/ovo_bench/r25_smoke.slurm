#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:50:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r25_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/r25_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
V=${V:-iA_69g87Ilw}
D=results/r25_smoke/$SLURM_JOB_ID
mkdir -p $D/a1 $D/a0
# 1) reference: ovo_stream6 store A on the same video (seed index 0 in both scripts), same job / GPU
$PY ovo_stream6.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --cond store --score use --buckets 0 --M 8192 --videos=$V --out $D/s6_smoke.jsonl
# 2) ovo_stream25 with and without description attribution
$PY ovo_stream25.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --attr 1 --videos=$V --outdir $D/a1
$PY ovo_stream25.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --attr 0 --videos=$V --outdir $D/a0
export D V
$PY - <<'PYEOF'
import json, os, numpy as np
D=os.environ['D']; V=os.environ['V']
a={r['id']:r['logits'] for r in map(json.loads, open(f'{D}/s6_smoke.jsonl')) if r.get('kind')=='q' and r['reading']=='main'}
r1=[json.loads(l) for l in open(f'{D}/a1/v/{V}.jsonl')]; r0=[json.loads(l) for l in open(f'{D}/a0/v/{V}.jsonl')]
b1={r['id']:r['logits'] for r in r1 if r['kind']=='q'}; b0={r['id']:r['logits'] for r in r0 if r['kind']=='q'}
g1=sum(a[i]==b1.get(i) for i in a); print('GATE1 ovo_stream25 attr=1 == ovo_stream6 main logits: %d / %d (video has %d q)' % (g1, len(a), len(b1)))
g2=sum(b0[i]==b1[i] for i in b1); print('GATE2 attr=0 == attr=1 logits: %d / %d' % (g2, len(b1)))
v1=[r for r in r1 if r['kind']=='video'][0]; v0=[r for r in r0 if r['kind']=='video'][0]
print('GATE3 rng_end equal:', v1['rng_end']==v0['rng_end'], v1['rng_end'], v0['rng_end'])
ev=[r for r in r1 if r['kind']=='event']
R=json.load(open(f'results/lvb_s18/rec/{V}.json'))
print('events attributed', len(ev), 'of', R['n_events'], '(ovo-18 total) ; sec_attr_per_video_s', v1['sec_attr_per_video_s'], 'sec_per_chunk', v1['sec_per_chunk'], 'mem_GB', v1['mem_GB'])
print('example event', ev[len(ev)//2] if ev else None)
z=np.load(f'{D}/a1/v/{V}.npz'); z0=np.load(f'{D}/a0/v/{V}.npz'); print({k: z[k].shape for k in z.files})
same=[k for k in z0.files if not k.startswith('e_')]
g4=all(np.array_equal(z[k], z0[k]) for k in same) and set(same)==set(k for k in z.files if not k.startswith('e_')); print('GATE4 store logs bitwise equal attr=1 vs attr=0:', g4, same)
g5=len(np.unique(z['fz_tid']))==len(z['fz_tid']) and len(np.unique(z['g_mem']))==len(z['g_mem']); print('GATE5 no duplicate frozen / grouped token ids:', g5)
rp=dict(zip(z['g_mem'].tolist(), z['g_rep'].tolist())); g6=all(rp[r]==r for r in set(z['g_rep'].tolist())); print('GATE6 every representative maps to itself:', g6)
qk=[k for k in z.files if k.startswith('q') and k.endswith('_tid')]; g7=True
for k in qk:
    t=z[k]; kd=z[k.replace('_tid','_kind')]; reps=set(z['g_rep'].tolist()); mem=set(z['g_mem'].tolist()); fzs=set(z['fz_tid'].tolist())
    g7 &= set(t[kd==1].tolist())<=reps and not (set(t[(kd==2)|(kd==4)].tolist()) & mem) and set(t[kd==4].tolist())<=fzs
print('GATE7 present-set consistency (kind1 in reps, kind2/4 not grouped, kind4 frozen):', g7)
g8=len(ev)==R['n_events']; print('GATE8 all ovo-18 events attributed:', g8)
ok = g1==len(a)==len(b1) and g2==len(b1) and v1['rng_end']==v0['rng_end'] and g4 and g5 and g6 and g7 and g8
print('SMOKE GATES', 'PASS' if ok else 'FAIL')
PYEOF
$PY analyze_r25.py $D/a1 2>&1 | tail -30
