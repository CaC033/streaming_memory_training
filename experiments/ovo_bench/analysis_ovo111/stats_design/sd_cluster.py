
import json,glob,os,collections
import numpy as np
B='.'
dirs={'v150':'results/r111/train/val_step150','d150':'results/r111/train/diag_step150','v100':'results/r111/train/val_step100','v50':'results/r111/train/val_step50'}
D={}
for nm,d in dirs.items():
    D[nm]={}
    for f in sorted(glob.glob(d+'/*.jsonl')):
        s=os.path.basename(f)[:-6]
        for line in open(f):
            r=json.loads(line)
            if r['kind']=='q': D[nm][(s,r['id'])]=r
keys=sorted(D['v150']); streams=sorted(set(k[0] for k in keys))
# union-find over streams sharing a question id or a stem video
par={s:s for s in streams}
def fd(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
by=collections.defaultdict(set)
for k in keys: by[D['v150'][k]['stem']].add(k[0]); by['id:'+k[1]].add(k[0])
for v in by.values():
    v=list(v)
    for x in v[1:]: par[fd(x)]=fd(v[0])
comp=sorted(set(fd(s) for s in streams)); cidx=np.array([comp.index(fd(k[0])) for k in keys])
print('流连通块数',len(comp),'块大小',sorted(collections.Counter(cidx).values(),reverse=True))
rng=np.random.default_rng(2)
def c(nm,rd): return np.array([int(np.argmax(D[nm][k]['lg'][rd])==D[nm][k]['gt']) for k in keys])
first={}
for i,k in enumerate(keys): first.setdefault(k[1],i)
dedup=np.zeros(len(keys),bool); dedup[list(first.values())]=True
sidx=np.array([streams.index(k[0]) for k in keys])
def boot(v,cl,mask):
    n=cl.max()+1; W=rng.multinomial(n,[1/n]*n,size=5000); v=np.asarray(v,float)*mask
    b=W@np.bincount(cl,weights=v,minlength=n); o=v.sum(); lo,hi=np.percentile(b,[2.5,97.5]); p=np.mean(np.abs(b-o)>=abs(o)) if o else 1.0
    return f'{o:+.0f} [{lo:+.0f}, {hi:+.0f}] SE {b.std():.1f} p {p:.3f}'
print('| 对比 | 子集 | 按流(20) | 按连通块 | 按连通块+题号去重 |'); print('|---|---|---|---|---|')
for nm,bud,pre in (('v150','2048',''),('v150','2048','del_'),('v150','8192',''),('v100','2048',''),('v50','8192','')):
    H=(c(nm,'qonly')==0)&(c(nm,pre+'none_'+bud)==0)
    for lab,(x,y) in (('本视频 − 别的视频',('own','other')),('本视频 − 不读',('own','none'))):
        d=c(nm,f'{pre}{x}_{bud}')-c(nm,f'{pre}{y}_{bud}')
        for sub,m in (('全部',np.ones(len(keys),bool)),('难题',H)):
            print(f'| {nm} {bud} {pre or "keep"} {lab} | {sub}({m.sum()}/{(m&dedup).sum()}) | {boot(d,sidx,m)} | {boot(d,cidx,m)} | {boot(d,cidx,m&dedup)} |')
for bud,pre in (('2048',''),('2048','del_')):
    d=c('d150',f'{pre}own_{bud}')-c('d150',f'{pre}mean_{bud}'); H=(c('d150','qonly')==0)&(c('d150',pre+'none_'+bud)==0)
    for sub,m in (('全部',np.ones(len(keys),bool)),('难题',H)):
        print(f'| d150 {bud} {pre or "keep"} 本视频 − 平均段 | {sub}({m.sum()}/{(m&dedup).sum()}) | {boot(d,sidx,m)} | {boot(d,cidx,m)} | {boot(d,cidx,m&dedup)} |')

