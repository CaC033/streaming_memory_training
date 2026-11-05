
import json, glob, os, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
exec(open(E+'/ovo_bench/analysis_ideation12/err_inv.py').read().split("for k,v in S.items()")[0])
full={**S['full_a'],**S['full_b']}
Q={}
for line in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[d['id']]=d
# evidence-only / question-only (76 videos, 1 fps 320x240, older setting)
EV={}
for f in glob.glob(E+'/memory_splice/results/lvb_evonly/p*.jsonl'):
    for line in open(f):
        x=json.loads(line); r=x['res']; gt='ABCDEFGH'.index(x['answer'])
        EV[int(x['uid'])]={k:int(np.argmax(v)==gt) for k,v in r.items()}
ids=sorted(Q)
LET='ABCD'
rows=[]
for i in ids:
    q=Q[i]
    a=[S[k][i]['correct'] for k in ('A_abl','A_r22','A_s18') if i in S[k]]
    A=int(sum(a)*2>len(a)); stable=int(len(set(a))==1)
    F=full[i]['correct'] if i in full else None
    b=S['boost'].get(i)
    nb=b.get('n_boost') if b else None; B=b['correct'] if b else None
    ev=EV.get(i,{})
    span=(q['ev_b']-q['ev_a']) if q.get('ev_a') is not None and q.get('ev_b') is not None else None
    age=(q['realtime']-q['ev_b']) if q.get('ev_b') is not None else None
    rows.append(dict(id=i,video=q['video_rel'],task=q['task'],A=A,stable=stable,F=F,nb=nb,B=B,
        EV=ev.get('evidence only, 1 fps, 320x240'),QO=ev.get('question only'),span=span,age=age,dur=q['duration'],
        win=S['win_b'][i]['correct'] if i in S['win_b'] else None, A16=S['A16'][i]['correct'] if i in S['A16'] else None))
json.dump(rows, open(E+'/ovo_bench/analysis_ideation12/err_rows.json','w'))
N=len(rows); pc=lambda n: f'{n} ({100*n/N:.1f}%)'
print('questions', N, '| A majority acc', round(100*np.mean([r['A'] for r in rows]),1), '| A unstable across 3 runs', pc(sum(1-r['stable'] for r in rows)))
print('EV/QO available for', sum(r['EV'] is not None for r in rows), 'questions')
def cat(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return '0 noise (A runs disagree)'
    if r['F']==1:
        if r['nb'] is None: return '1? memory loss, store content unknown'
        if r['nb']==0: return '1a memory loss: evidence not in store'
        return '1b memory loss: evidence stored, boost fixes' if r['B']==1 else '1c memory loss: evidence stored, boost does not fix'
    # full KV also wrong
    if r['EV'] is None: return '2? full KV also wrong, no evidence-only run'
    if r['EV']==1: return '2a full KV wrong, evidence-only right (long-context distraction)'
    return '2b full KV and evidence-only wrong (model cannot, at this resolution)'
C=collections.Counter(cat(r) for r in rows)
for k in sorted(C): print(f'  {k:70s} {pc(C[k])}')
# A right but full wrong
print('A right & full wrong', pc(sum(r['A']==1 and r['F']==0 for r in rows)))
# subtags for wrong
wrong=[r for r in rows if r['A']==0 and r['stable']==1]
print('stable A-wrong', len(wrong))
def tag_span(r): 
    s=r['span']; 
    return 'span?' if s is None else ('span<=10s' if s<=10 else 'span10-120s' if s<=120 else 'span>120s')
for key,fn in [('span',tag_span),('task',lambda r:r['task'])]:
    print('== by', key)
    tab=collections.defaultdict(collections.Counter)
    for r in wrong: tab[fn(r)][cat(r).split(' ')[0]]+=1
    tot=collections.Counter(fn(r) for r in rows)
    for k in sorted(tab): print(f'  {k:28s} all={tot[k]:4d} wrong={sum(tab[k].values()):4d} ', dict(sorted(tab[k].items())))
# question-only guessable among wrong with EV data
w2=[r for r in wrong if r['QO'] is not None]
print('among stable A-wrong with question-only run:', len(w2), 'question-only right', sum(r['QO'] for r in w2))
# evidence stored count distribution among 1a/1b/1c
nbs=[r['nb'] for r in rows if r['nb'] is not None]
print('n_boost (stored evidence entries) median', np.median(nbs), 'share zero', round(np.mean([n==0 for n in nbs]),3))
for k in ['1a','1b','1c']:
    rr=[r for r in wrong if cat(r).startswith(k)]
    if rr: print(k, 'median age s', np.median([r['age'] for r in rr if r['age'] is not None]), 'median span s', np.median([r['span'] for r in rr if r['span'] is not None]), 'tasks', collections.Counter(r['task'] for r in rr).most_common(3))

