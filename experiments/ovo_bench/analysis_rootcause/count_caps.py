
import json, glob, os, re
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; OB=E+'/ovo_bench'
CQ=json.load(open(OB+'/analysis_rootcause/count_q.json'))
Q={}
for l in open(OB+'/data/lvb_full_stream.jsonl'):
    q=json.loads(l); Q[q['id']]=q
NUMW=['zero','one','two','three','four','five','six','seven','eight','nine','ten','eleven','twelve','thirteen','fourteen','fifteen','sixteen','seventeen','eighteen','nineteen','twenty']
def stem(w):
    w=re.sub(r'[^a-z0-9]','',w.lower())
    for suf,mn in (('ies',5),('ing',6),('ed',5),('es',5),('s',4)):
        if w.endswith(suf) and len(w)>=mn and not w.endswith('ss'): return w[:-len(suf)]+('y' if suf=='ies' else '')
    return w
def toks(t): return [stem(w) for w in re.findall(r"[A-Za-z0-9']+",t)]
out=[]
for c in CQ:
    q=Q[c['id']]; v=q['video_rel']; f=E+'/memory_splice/results/lvb_cap_hr/'+v+'.json'
    if not os.path.exists(f) or q.get('ev_a') is None: continue
    d=json.load(open(f)); a,b=q['ev_a'],q['ev_b']
    caps=[(t0,t1,cap) for (t0,t1),cap in zip(d['chunk_times'],d['captions']) if (t0+t1)/2<=q['realtime']+1e-6 and t1>=a-16 and t0<=b+16]
    syn=set()
    for s in c['syn']:
        syn |= set(toks(s)) - {'of','the','a'}
    men=0; numstated=[]; allnums=[]
    for t0,t1,cap in caps:
        tk=toks(cap)
        if syn & set(tk): men+=1
        for j,w in enumerate(tk):
            n=int(w) if w.isdigit() else (NUMW.index(w) if w in NUMW else None)
            if n is None: continue
            allnums.append(n)
            if syn & set(tk[j+1:j+4]): numstated.append(n)
    out.append(dict(id=c['id'],n_in=len(caps),n_mention=men,nums_stated=numstated,nums_any=allnums[:50],opts=c['nums'],gt=c['gt'],
        sample=' | '.join(f'[{t0}-{t1}] {cap}' for t0,t1,cap in caps if syn & set(toks(cap)))[:1500]))
json.dump(out,open(OB+'/analysis_rootcause/count_caps.json','w'))
print(len(out))
