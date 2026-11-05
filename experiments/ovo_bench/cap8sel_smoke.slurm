#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-l40s-preempt,gpu-a100-preempt,gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=00:50:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/cap8sel_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/cap8sel_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
V=iA_69g87Ilw
# 0) 8-s captions of the smoke video (same script and output folder as the main caption run; skipped if present)
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice
$PY lvb_cap8.py --out results/lvb_cap8 --videos $V
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
D=results/lvb_cap8sel_smoke/$SLURM_JOB_ID
mkdir -p $D
# 1) reference: ovo_stream6 store A on the same single video (seed index 0 in both scripts), same job / GPU
$PY ovo_stream6.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --cond store --score use --buckets 0 --M 8192 --videos=$V --out $D/s6_smoke.jsonl
# 2) ovo_stream12: A, C, Xnull (caption forward + restore, C scores), X
$PY ovo_stream12.py --qfile data/lvb_full_stream.jsonl --prompt ours --align end --M 8192 --variants A,C,Xnull,X --videos=$V --outdir $D
# 3) gates
export D V
$PY - <<'PYEOF'
import json, os, subprocess
D=os.environ['D']; V=os.environ['V']
print('GPU', subprocess.run(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],capture_output=True,text=True).stdout.strip())
a={r['id']:r['logits'] for r in map(json.loads, open(f'{D}/s6_smoke.jsonl')) if r.get('kind')=='q' and r['reading']=='main'}
rs=[json.loads(l) for l in open(f'{D}/v/{V}.jsonl')]
b={}
for r in rs:
    if r['kind']=='q': b.setdefault(r['variant'],{})[r['id']]=r
g1=sum(a[i]==b['A'][i]['logits'] for i in a); print('GATE1 A == ovo_stream6 main logits: %d / %d identical (video has %d questions)' % (g1, len(a), len(b['A'])))
g2=sum(b['Xnull'][i]['logits']==b['C'][i]['logits'] and b['Xnull'][i]['ev_kept']==b['C'][i]['ev_kept'] for i in b['C']); print('GATE2 Xnull == C (logits, ev_kept): %d / %d' % (g2, len(b['C'])))
rng={r['variant']:r['rng_end'] for r in rs if r['kind']=='video'}; print('GATE3 rng_end equal across variants:', len(set(rng.values()))==1, rng)
pend={r['variant']:r['max_unreleased_pending'] for r in rs if r['kind']=='video'}; print('GATE4 hold empty with 8-s units (max_unreleased_pending == 0 for C, Xnull, X):', pend)
cj=json.load(open(f'/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/lvb_cap8/{V}.json'))
ul=[b_-a_ for a_,b_ in cj['chunk_times']]; print('caption units', len(ul), 'lengths', sorted(set(ul)), 'tokens max', max(cj['n_tokens']), 'latency', cj['sec_latency_single'], 'batched s/unit', cj['sec_per_chunk_batched'], cj['gpu'])
print('example captions:', cj['captions'][:2])
for x in ('C','X'): print(x, 'logits differ from A on', sum(b[x][i]['logits']!=b['A'][i]['logits'] for i in b['A']), 'of', len(b['A']), '; preds differ', sum(b[x][i]['pred']!=b['A'][i]['pred'] for i in b['A']))
for r in rs:
    if r['kind']=='video': print({k:r[k] for k in ('variant','sec_stream','sec_per_chunk','sec_attr','n_attr','sec_attr_per_video_s','mem_GB','gpu','rng_end','max_unreleased_pending','n_units','n_unit_incomplete','store_vis_by_decile','caption_cover')})
u=[r for r in rs if r['kind']=='unit']
print('unit rows', len(u), 'example', u[len(u)//2] if u else None)
ok = g1==len(a)==len(b['A']) and g2==len(b['C']) and len(set(rng.values()))==1 and all(pend[x]==0 for x in ('C','Xnull','X')) and max(ul)<=8
print('SMOKE GATES', 'PASS' if ok else 'FAIL')
PYEOF
$PY analyze_cap8sel.py $D $D/summary.json 1 2>&1 | tail -60
