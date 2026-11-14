
import json,glob,os,collections
import numpy as np
D={}
for nm,d in {'v150':'results/r111/train/val_step150','d150':'results/r111/train/diag_step150'}.items():
    D[nm]={}
    for f in sorted(glob.glob(d+'/*.jsonl')):
        s=os.path.basename(f)[:-6]
        for line in open(f):
            r=json.loads(line)
            if r['kind']=='q': D[nm][(s,r['id'])]=r
keys=sorted(D['v150']); streams=sorted(set(k[0] for k in keys)); sidx=np.array([streams.index(k[0]) for k in keys])
first={}
for i,k in enumerate(keys): first.setdefault(k[1],i)
dd=np.zeros(len(keys),bool); dd[list(first.values())]=True
rng=np.random.default_rng(3); W=rng.multinomial(20,[1/20]*20,size=5000)
def c(nm,rd): return np.array([int(np.argmax(D[nm][k]['lg'][rd])==D[nm][k]['gt']) for k in keys])
def boot(v,m):
    v=np.asarray(v,float)*m; b=W@np.bincount(sidx,weights=v,minlength=20); o=v.sum(); lo,hi=np.percentile(b,[2.5,97.5]); p=np.mean(np.abs(b-o)>=abs(o)) if o else 1.0
    return f'{o:+.0f} [{lo:+.0f}, {hi:+.0f}] SE {b.std():.1f} MDE {2.8*b.std():.1f} p {p:.3f}'
print('| 对比（第 150 步，按题号去重后按流自助）| 全部 | 难题 |'); print('|---|---|---|')
for nm,bud,pre,x,y in (('v150','2048','','own','other'),('v150','2048','del_','own','other'),('v150','8192','','own','other'),('v150','2048','','own','none'),('v150','2048','del_','own','none'),('d150','2048','','own','mean'),('d150','2048','del_','own','mean')):
    H=(c(nm,'qonly')==0)&(c(nm,pre+'none_'+bud)==0); d=c(nm,f'{pre}{x}_{bud}')-c(nm,f'{pre}{y}_{bud}')
    print(f'| {nm} {bud} {pre or "keep"} {x} − {y} | ({dd.sum()}) {boot(d,dd)} | ({(H&dd).sum()}) {boot(d,H&dd)} |')

