#!/bin/bash
#SBATCH -A punim2888
#SBATCH -p gpu-a100,gpu-a100-short,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH -o /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/ins14_smoke_%j.out
#SBATCH -e /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/logs/ins14_smoke_%j.err
export TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/pylib
cd /data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
nvidia-smi --query-gpu=name --format=csv,noheader
V=${SV:-Z4HGQL_McDQ}
COMMON="--qfile data/lvb_full_stream.jsonl --videos=$V --prompt ours --align end --M 8192 --cond store --score use --skip_boost 1 --zthr ${ZT:-1.0}"
$PY ovo_stream14.py $COMMON --write 0 --insdir lvb_ins_smoke/rec --out results/lvb_ins14_smoke/nowrite.jsonl
$PY ovo_stream14.py $COMMON --write 1 --insdir lvb_ins_smoke/rec --out results/lvb_ins14_smoke/write.jsonl
$PY - <<'EOF'
import json,statistics as st,os
def load(f): return {json.loads(l)['id']:json.loads(l) for l in open(f) if '"reading": "main"' in l}
a=load('results/lvb_ins14_smoke/nowrite.jsonl'); b=load('results/lvb_ins14_smoke/write.jsonl')
same_l=sum(a[i]['logits']==b[i]['logits'] for i in a); same_fp=sum(a[i]['store_fp']==b[i]['store_fp'] for i in a)
print('CHECK main logits identical',same_l,'/',len(a),' store fingerprint identical',same_fp,'/',len(a))
v=os.environ.get('SV','Z4HGQL_McDQ'); R=json.load(open(f'results/lvb_ins_smoke/rec/{v}.json'))
L=[b_-a_ for a_,b_,_ in R['events']]
print('events',R['n_events'],'triggers',R['triggers'],'mean len %.1f s median %.1f'%(st.mean(L),st.median(L)),'merges',R['n_merge'],'record tok',R['record_tok'],'levels',R['levels'])
print('write s %.1f merge s %.1f total s %.1f video s %d -> write+merge per video s %.3f, total per video s %.3f; gen tok %d prompt tok %d hit %d'%(R['write_s'],R['merge_s'],R['total_s'],R['video_s'],(R['write_s']+R['merge_s'])/R['video_s'],R['total_s']/R['video_s'],R['write_gen_tok'],R['write_prompt_tok'],R['write_hit_limit']))
for e in R['events'][:3]+R['events'][len(R['events'])//2:len(R['events'])//2+2]: print(' ',e[0],e[1],e[2][:250])
rows=[json.loads(l) for l in open('results/lvb_ins14_smoke/write.jsonl') if '"kind": "q"' in l]
import collections; acc=collections.Counter(); n=collections.Counter()
for r in rows: acc[r['reading']]+=r['correct']; n[r['reading']]+=1
print({k:'%d/%d'%(acc[k],n[k]) for k in n})
EOF

