
import json, glob, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
rng=np.random.default_rng(0)
rows={r['id']:r for r in json.load(open(E+'/ovo_bench/analysis_ideation12/err_rows.json'))}
Q={}
for l in open(E+'/ovo_bench/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[d['id']]=d
def bucket(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return 'noise'
    if r['F']==1: return 'mem_lost'
    if r['EV'] is None: return 'noEV'
    return 'D1' if r['EV']==1 else 'D2'
# ---------- ms-42 cells
F={}
for f in sorted(glob.glob(E+'/memory_splice/results/lvb_fact/p*.jsonl')):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind') not in (None,'q'): continue
        gt='ABCDEFGH'.index(x['answer']); res={}
        for k,v in x['res'].items():
            v=np.array(v); o=np.delete(v,gt)
            res[k.split(' ')[0]]=(int(np.argmax(v)==gt), float(v[gt]-o.max()))
        F[int(x['uid'])]=dict(video=x['video'],res=res,a=x['a'],b=x['b'])
print('lvb_fact questions',len(F),'videos',len({v['video'] for v in F.values()}))
def boot(ids, fn, B=2000):
    vids=collections.defaultdict(list)
    for i in ids: vids[F[i]['video'] if i in F else rows[i]['video']].append(i)
    V=list(vids); pt=fn(ids); bs=[]
    for _ in range(B):
        s=rng.choice(len(V),len(V)); ii=[j for k in s for j in vids[V[k]]]
        bs.append(fn(ii))
    lo,hi=np.percentile(bs,[2.5,97.5]); return pt,lo,hi,np.std(bs)
def acc(c): return lambda ii: np.mean([F[i]['res'][c][0] for i in ii])
def dif(c1,c0,m=0): return lambda ii: np.mean([F[i]['res'][c1][m]-F[i]['res'][c0][m] for i in ii])
fmt=lambda t: f"{t[0]:+.3f} [{t[1]:+.3f},{t[2]:+.3f}]"
pops={'all974':list(F)}
ov=[i for i in F if i in rows]
B=collections.Counter(bucket(rows[i]) for i in ov); print('bucket counts within lvb_fact overlap',dict(B))
pops['D1(121 bucket)']=[i for i in ov if bucket(rows[i])=='D1']
pops['F0&EV1 (any A)']=[i for i in ov if rows[i]['F']==0 and rows[i]['EV']==1]
pops['F0 (full wrong)']=[i for i in ov if rows[i]['F']==0]
pops['F1&EV1 (both right)']=[i for i in ov if rows[i]['F']==1 and rows[i]['EV']==1]
for name,ii in pops.items():
    nv=len({F[i]['video'] for i in ii})
    print(f"\n== {name}: n={len(ii)} videos={nv}")
    print('  acc', {c: round(acc(c)(ii),3) for c in ['1','A','C','3','B']})
    tot=dif('3','1')(ii)
    for lab,(c1,c0) in [('clean encoding A-1',('A','1')),('window C-A',('C','A')),('answer-time state 3-C',('3','C')),('total 3-1',('3','1'))]:
        t=boot(ii,dif(c1,c0)); tm=boot(ii,dif(c1,c0,1),B=1000)
        sh=t[0]/tot if abs(tot)>1e-9 else float('nan')
        print(f"  {lab:24s} acc {fmt(t)} share {sh:.2f} | margin {fmt(tm)}")
    dd=[i for i in ii if 'D' in F[i]['res']]
    if dd: print('  A-D (own vs other-video state, n=%d)'%len(dd), fmt(boot(dd,dif('A','D'))))
# ---------- encoding-side dose response from ms-42: A-1 by minutes before evidence
print('\n== ms-42 clean-encoding gain (A-1) by minutes of content before the evidence (all974 and F0 subset)')
bins=[(0,1),(1,3),(3,10),(10,30),(30,60),(60,1e9)]
for name in ['all974','F0 (full wrong)']:
    for lo,hi in bins:
        ii=[i for i in pops[name] if lo*60<=Q[i]['ev_a']<hi*60]
        if len(ii)<5: print(f'  {name} pre {lo}-{hi} min n={len(ii)}'); continue
        t=boot(ii,dif('A','1'),B=1000); tm=boot(ii,dif('A','1',1),B=1000)
        print(f"  {name:16s} pre {lo:>2}-{hi if hi<1e8 else 'inf'} min n={len(ii):4d} acc1={acc('1')(ii):.3f} A-1 {fmt(t)} margin {fmt(tm)}")
    lo3=[i for i in pops[name] if Q[i]['ev_a']<180]; hi3=[i for i in pops[name] if Q[i]['ev_a']>=180]
    print(f"  {name}: pre<3min n={len(lo3)} A-1={dif('A','1')(lo3):+.3f}; pre>=3min n={len(hi3)} A-1={dif('A','1')(hi3):+.3f}")
json.dump({k:v for k,v in pops.items()}, open(E+'/ovo_bench/analysis_ideation12/gate_c1c3_pops.json','w'))

