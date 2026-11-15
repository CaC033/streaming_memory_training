
import json, glob, os, sys, time
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
t0=time.time()
ids=[66,68,70,71,75]+list(range(77,125))
cat={}
for i in ids:
    if i==115: continue
    root=f'{B}/results/r{i}'
    if not os.path.isdir(root): continue
    cands=set()
    for pat in ('*.jsonl','*/*.jsonl','*/*/*.jsonl'):
        for f in glob.glob(f'{root}/{pat}'):
            if os.path.getsize(f)>60e6: continue
            cands.add(f)
    # group: per-video dirs -> group by dir ; single files -> by file
    groups={}
    for f in sorted(cands):
        d=os.path.dirname(f); bn=os.path.basename(f)
        groups.setdefault(d,[]).append(f)
    for d,fs in groups.items():
        # decide whether directory is "per-video" (many files with same schema) : test first file
        try:
            first=None
            for l in open(fs[0]):
                r=json.loads(l)
                if isinstance(r,dict) and r.get('kind')=='q': first=r;break
        except Exception as e: continue
        if first is None: continue
        if not ('lg' in first or 'R' in first): continue
        # per-file summary
        per={}
        for f in fs:
            nq=0; vids=set(); conds=None
            try:
                for l in open(f):
                    r=json.loads(l)
                    if r.get('kind')!='q': continue
                    nq+=1; vids.add(r.get('video'))
                    if conds is None:
                        conds=list(r['lg'].keys()) if 'lg' in r else list(r['R'].keys())
            except Exception as e: continue
            if nq: per[os.path.basename(f)]=(nq,len(vids),conds)
        if not per: continue
        tot=sum(v[0] for v in per.values())
        allconds=[]
        for v in per.values():
            for c0 in v[2] or []:
                if c0 not in allconds: allconds.append(c0)
        cat[d.replace(B+'/results/','')]={'files':len(per),'nq':tot,'conds':allconds,'perfile':{k:(v[0],v[1]) for k,v in list(per.items())[:60]}}
json.dump(cat,open('catalog.json','w'),indent=0)
for d,v in cat.items():
    cs=v['conds']; base=sorted({c0.split('@')[0] for c0 in cs}); orders=sorted({c0.split('@')[1] for c0 in cs if '@' in c0})
    pf=v['perfile']; single = v['files']<20
    print(d,'| files',v['files'],'nq',v['nq'],'| orders',orders,'|',base[:40], ('| '+str({k:x for k,x in list(pf.items())[:30]}) if single and v['files']>1 else ''))
print('sec',time.time()-t0)

