
import json, numpy as np, sys
sys.argv=['x','results/r60']
exec(open('an60.py').read().split("G = {'D1run'")[0])
G = {'D1run': [r for r in rows if r['role'] == 'D1run'], 'ctlrun': [r for r in rows if r['role'] == 'ctlrun']}
rng = np.random.default_rng(61); NB=2000
vids = sorted({r['video'] for g in G.values() for r in g})
by = {g: {v: [r for r in G[g] if r['video']==v] for v in vids} for g in G}
def stat(fn):
    est = fn(G['D1run'], G['ctlrun']); bs=[]
    for _ in range(NB):
        s = rng.choice(vids, len(vids)); a=[r for v in s for r in by['D1run'][v]]; b=[r for v in s for r in by['ctlrun'][v]]
        if a and b: bs.append(fn(a,b))
    lo,hi=np.percentile(bs,[2.5,97.5]); return [round(est,4), round(lo,4), round(hi,4)]
d = lambda rs,c1,c2: np.mean([r['m'][c1]-r['m'][c2] for r in rs])
out={}
for ln in ('L15_19_23','all8','L15','L23'):
    out[f'{ln}: (own-rand) D1 minus ctl'] = stat(lambda a,b: d(a,f'own_{ln}_all',f'rand_{ln}_all') - d(b,f'own_{ln}_all',f'rand_{ln}_all'))
    out[f'{ln}: (own-other) D1 minus ctl'] = stat(lambda a,b: d(a,f'own_{ln}_all',f'other_{ln}_all') - d(b,f'own_{ln}_all',f'other_{ln}_all'))
    out[f'{ln}: own-rand / gap, D1'] = stat(lambda a,b: d(a,f'own_{ln}_all',f'rand_{ln}_all') / np.mean([r['mb']['own']-r['m']['none'] for r in a]))
gap = np.mean([r['mb']['own']-r['m']['none'] for r in G['D1run']]); out['gap_D1 (own clip margin - full KV margin)'] = round(float(gap),4)
# evidence share including suffix normalisation: share of video-key mass (exclude prefix and suffix)
for g in G:
    for c in ('none','own_L15_19_23_all','rand_L15_19_23_all','other_L15_19_23_all','own_all8_all'):
        h=[]; vm=[]; sm=[]
        for r in G[g]:
            z=np.load(f"results/r60/npz/{r['id']}.npz"); cn=list(z['cond']); A=z['am'].astype(float)[cn.index(c)]
            M=A[MID]; h.append(float((M[:,:,2]/(M[:,:,1]+M[:,:,2]+1e-12)).mean())); vm.append(float((M[:,:,1]+M[:,:,2]).mean())); sm.append(float(M[:,:,3].mean()))
        out[f'{g}|{c}: L15/19/23 evidence / video mass, mean'] = round(float(np.mean(h)),4); out[f'{g}|{c}: video mass'] = round(float(np.mean(vm)),4); out[f'{g}|{c}: suffix mass'] = round(float(np.mean(sm)),4)
# clip base share for reference (same normalisation)
for g in G:
    h=[]
    for r in G[g]:
        z=np.load(f"results/r60/npz/{r['id']}.npz"); bn=list(z['base']); A=z['bam'].astype(float)[bn.index('own')][MID]; h.append(float((A[:,:,2]/(A[:,:,1]+A[:,:,2]+1e-12)).mean()))
    out[f'{g}|own clip run: evidence / video mass'] = round(float(np.mean(h)),4)
# rotation flip-to-right baseline vs swaps for D1
out['D1 fixed: rotation of options (no replacement)'] = int(sum(r['ok']['none_rot'] for r in G['D1run']))
# per-question: own L15_19_23 fixes that rand and other do not
a=G['D1run']; out['D1 four-way own/rand fixed (both, own only, rand only, neither) L15_19_23'] = [sum(r['ok']['own_L15_19_23_all'] and r['ok']['rand_L15_19_23_all'] for r in a), sum(r['ok']['own_L15_19_23_all'] and not r['ok']['rand_L15_19_23_all'] for r in a), sum((not r['ok']['own_L15_19_23_all']) and r['ok']['rand_L15_19_23_all'] for r in a), sum((not r['ok']['own_L15_19_23_all']) and not r['ok']['rand_L15_19_23_all'] for r in a)]
json.dump(out, open('results/r60/an60b.json','w'), indent=1); print(json.dumps(out, indent=0))
