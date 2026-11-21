
P2=[]
for r in R:
    own,oth=KEY[r]
    for k in ['r0',own,oth]:
        if f'{k}@o0' not in R[r][ids[0]]['lg'] and k=='r0': continue
        c=collections.Counter(am(R[r][i]['lg'][f'{k}@o{o}']) for i in ids for o in range(4))
        P2.append(f'{r} {k} positions over 4 orders {[c[j] for j in range(4)]}')
# gt position over 4 orders
c=collections.Counter((R['130'][i]['gt']-o)%len(R['130'][i]['lg']['r0@o0']) for i in ids for o in range(4)); P2.append(f'gt positions {[c[j] for j in range(4)]}')
# contextual-calibration style baseline: subtract per-position mean logit, estimated on the OTHER runs? use leave-one-video-out on store-only, per order
import math
def lsm(v): m=max(v); s=math.log(sum(math.exp(x-m) for x in v))+m; return [x-s for x in v]
for r in ['130']:
    x0=R[r]
    vids=sorted({x0[i]['video'] for i in ids})
    tot=0
    for o in range(4):
        for i in ids:
            others=[j for j in ids if x0[j]['video']!=x0[i]['video'] and len(x0[j]['lg']['r0@o0'])==len(x0[i]['lg']['r0@o0'])]
            n=len(x0[i]['lg']['r0@o0']); mu=[sum(lsm(x0[j]['lg'][f'r0@o{o}'])[p] for j in others)/len(others) for p in range(n)]
            v=[a-b for a,b in zip(lsm(x0[i]['lg'][f'r0@o{o}']),mu)]
            tot+= am(v)==(x0[i]['gt']-o)%n
        if o==0: o0=tot
    P2.append(f'store-only with leave-one-video-out per-position offset (run 130): o0 {o0}, 4-order total {tot} (avg {tot/4:.1f})')
print('\n'.join(P2))
