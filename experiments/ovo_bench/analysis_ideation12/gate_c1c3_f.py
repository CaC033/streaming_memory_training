
import json, os, collections
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rows=json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
S=[r for r in rows if r['A']==0 and r['stable']==1 and r['F']==0 and r['EV']==1 and Q[r['id']]['ev_a']>=180]
cnt=collections.Counter(r['video'] for r in S); dur={r['video']:r['dur']/3600 for r in rows}
ctrl=collections.Counter(r['video'] for r in rows if r['F']==1 and r['EV']==1)
cum=0;cq=0
for k,(v,n) in enumerate(cnt.most_common(14)):
    cum+=dur[v]; cq+=n; print(f'{v} d1={n} ctrl_bothright={ctrl[v]} dur_h={dur[v]:.2f} cum_h={cum:.2f} cum_q={cq}')
kd=E+'/ovo_bench/results/lvb_kvcodec'
print('kvcodec:', os.listdir(kd)[:20] if os.path.isdir(kd) else 'none')

