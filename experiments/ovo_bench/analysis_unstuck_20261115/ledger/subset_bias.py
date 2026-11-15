
import json, glob, numpy as np, os
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
sel=json.load(open(B+'/data/qsel51.json'))['videos']
for nm in ('qsel38_full.json','qsel40_full.json'):
    d=json.load(open(B+'/data/'+nm)); print(nm,type(d).__name__, (list(d.keys())[:10] if isinstance(d,dict) else (len(d), str(d[0])[:400])))
    if isinstance(d,dict):
        for k,v in list(d.items())[:6]: print('  ',k,str(v)[:300])
def load(dn):
    rows=[]
    for f in glob.glob(B+'/results/'+dn+'/*.jsonl'):
        for l in open(f):
            r=json.loads(l)
            if r.get('kind')=='q': rows.append(r)
    return rows
for dn,conds in (('r70/v',['S1','B0','B1','B2']),('r66/v',['S1','S3'])):
    rows=load(dn); insel=np.array([r['video'] in sel for r in rows]); gt=np.array([r['gt'] for r in rows])
    dur=np.array([r.get('nC',0) for r in rows])
    print(dn,'n',len(rows),'in 20 videos',insel.sum(),'rest',(~insel).sum(),'| median nC (video length in chunks) sel %.0f rest %.0f'%(np.median(dur[insel]),np.median(dur[~insel])))
    for c in conds:
        ok=np.array([int(np.argmax(r['R'][c]['lg'])==r['gt']) for r in rows])
        print('  ',c,'acc on 20 videos %.3f (%d/%d) | other 83 videos %.3f (%d/%d) | all %.3f'%(ok[insel].mean(),ok[insel].sum(),insel.sum(),ok[~insel].mean(),ok[~insel].sum(),(~insel).sum(),ok.mean()))
    if dn=='r70/v':
        a=np.array([int(np.argmax(r['R']['B1']['lg'])==r['gt']) for r in rows]); b=np.array([int(np.argmax(r['R']['S1']['lg'])==r['gt']) for r in rows])
        print('   B1-S1: on 20 videos %+d (%.1f pp), rest %+d (%.1f pp)'%((a-b)[insel].sum(),100*(a-b)[insel].mean(),(a-b)[~insel].sum(),100*(a-b)[~insel].mean()))
        tasks=sorted({r['task'] for r in rows})
        import collections
        cs=collections.Counter(r['task'] for r,i in zip(rows,insel) if i); cr=collections.Counter(r['task'] for r,i in zip(rows,insel) if not i)
        print('   task mix (share in 20 videos / share in rest):',{t:(round(cs[t]/insel.sum(),2),round(cr[t]/(~insel).sum(),2)) for t in tasks})

