
import json, glob, os, re, collections, numpy as np
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'; OB=E+'/ovo_bench'
def files(pats):
    out=[]
    for p in pats: out+=[f for f in glob.glob(OB+'/'+p, recursive=True) if os.path.isfile(f)]
    return sorted(out)
def load(pats, cond, reading='main', M=8192, score='use', pref=None):
    D={}
    for f in files(pats):
        if pref and not os.path.basename(f).startswith(pref): continue
        for line in open(f, errors='ignore'):
            try: x=json.loads(line)
            except: continue
            if x.get('kind') not in (None,'q') or 'logits' not in x: continue
            if x.get('cond')!=cond or x.get('reading')!=reading: continue
            if M and x.get('M')!=M: continue
            if score and x.get('score_kind')!=score: continue
            D[x['id']]=x
    return D
MT=['results/lvb_main/*.jsonl','results/lvb_topup/*.jsonl']
S={}
S['A_abl']=load(['results/lvb_abl/**/*.jsonl'],'store')
S['A_r22']=load(['results/r22/lvb_p*.jsonl'],'store')
S['A_s18']=load(['results/lvb_s18/**/*.jsonl'],'store')
S['A_grp']=load(MT,'store',pref='store_use_b0')
S['other_store']=load(MT,'store','other_store',pref='store_use_b0')
S['no_store']=load(MT,'store','no_store',pref='store_use_b0')
S['full']=load(MT,'full',pref='full_use_b0')
S['window']=load(MT,'window',pref='window_use_b0')
S['boost']=load(['results/lvb_sem/**/*.jsonl'],'store','boost_oracle')
print({k:len(v) for k,v in S.items()})
Q={}
for l in open(OB+'/data/lvb_full_stream.jsonl'):
    q=json.loads(l); Q[q['id']]=q
k0=list(Q)[0]; print('Q keys', sorted(Q[k0].keys()))
er={r['id']:r for r in json.load(open(OB+'/analysis_ideation12/err_rows.json'))}
EVO={}
for f in glob.glob(E+'/memory_splice/results/lvb_evonly/p*.jsonl'):
    for line in open(f):
        x=json.loads(line); EVO[int(x['uid'])]=x
CC={}
for f in glob.glob(E+'/memory_splice/results/lvb_capcheck/p*.jsonl'):
    for line in open(f):
        x=json.loads(line); CC[int(x['uid'])]=x
CT={}
for s in ('hr','old'):
    for f in glob.glob(OB+f'/results/lvb_captext_{s}/p*.jsonl'):
        for line in open(f):
            x=json.loads(line); CT.setdefault(x['id'],{})[s]=x
OM={}
for a in (0,1):
    for f in glob.glob(OB+f'/results/q3on/a{a}_p*.jsonl'):
        for line in open(f):
            x=json.loads(line)
            if x.get('kind')=='q': OM.setdefault(x['id'],{})[a]=x
OMS={}
for f in glob.glob(OB+'/results/q3on_smoke/*.jsonl'):
    for line in open(f):
        x=json.loads(line)
        if x.get('kind')=='q': OMS.setdefault(x['id'],{})[x['audio']]=x
print('omni',len(OM),'smoke',len(OMS))
ZR=E+'/lvu_oracle_ecbench/results/'
Z={}
for fn,tag in [('lvb_howmany_zoom_rows.json','z'),('lvb_howmany_zoom_dense_rows.json','zd'),('lvb_howmany_zoom_long_rows.json','zl')]:
    for r in json.load(open(ZR+fn)): Z.setdefault(int(r['uid']),{})[tag]=r
KIND=json.load(open(OB+'/analysis_ideation14/kind.json'))
STOP=set("""a an the of to in on at by for with from and or but is are was were be been being this that these those it its
he she they them his her their him who whom whose which what where when why how does did do done has have had not no yes
into onto over under than then there here as so such very just only also can could would should will shall may might
one two some any all each other another same about after before during while video scene shown show shows appear appears
man woman person people someone something thing first last final time""".split())
def stem(w):
    w=re.sub(r'[^a-z0-9]','',w.lower())
    for suf,mn in (('ies',5),('ing',6),('ed',5),('es',5),('s',4)):
        if w.endswith(suf) and len(w)>=mn and not w.endswith('ss'):
            return w[:-len(suf)]+('y' if suf=='ies' else '')
    return w
def words(t): return [stem(w) for w in re.findall(r"[A-Za-z0-9']+",t)]
def content(t): return set(w for w in words(t) if len(w)>=3 and w not in STOP)
CAP={}
for f in glob.glob(E+'/memory_splice/results/lvb_cap_hr/*.json'):
    d=json.load(open(f)); CAP[os.path.basename(f)[:-5]]=d
def capfeat(q):
    v=q['video_rel']
    if v not in CAP or q.get('ev_a') is None: return None
    d=CAP[v]; a,b=q['ev_a'],q['ev_b']
    qw=content(q['question']); ow=[content(o)-qw for o in q['options']]
    common=set.intersection(*ow) if ow else set(); ow=[o-common for o in ow]
    insp=[]; out=[]
    for (t0,t1),cap in zip(d['chunk_times'],d['captions']):
        mid=(t0+t1)/2
        if mid>q['realtime']+1e-6: continue
        if t1>=a-16 and t0<=b+16: insp.append((t0,t1,cap))
        else: out.append(cap)
    def best(caps):
        res=[]
        for o in ow:
            if not o: res.append(None); continue
            res.append(max([len(o & set(words(c)))/len(o) for c in caps] or [0.0]))
        return res
    qhit=[len(qw & set(words(c[2]))) for c in insp]
    return dict(n_in=len(insp), opt_hit_in=best([c[2] for c in insp]), opt_hit_out=best(out),
        n_qword_chunks=sum(1 for h in qhit if h>=max(1,min(2,len(qw)))), opt_words=[sorted(o) for o in ow],
        excerpt=' | '.join(f'[{t0}-{t1}] {c}' for t0,t1,c in insp)[:2500])
def lg(x): return [round(float(v),4) for v in x]
rows=[]
for i in sorted(Q):
    q=Q[i]; r=dict(id=i, video=q['video_rel'], task=q['task'], question=q['question'], options=q['options'],
        ev_a=q.get('ev_a'), ev_b=q.get('ev_b'), realtime=q['realtime'], duration=q['duration'])
    r['err']=er.get(i)
    L={}
    for k,D in S.items():
        if i in D: L[k]=lg(D[i]['logits']); r.setdefault('gt_src',{})[k]=D[i]['gt']
    if i in EVO:
        x=EVO[i]; r.setdefault('gt_src',{})['evonly']='ABCDEFGH'.index(x['answer'])
        for k,v in x['res'].items(): L['evo:'+k]=lg(v)
    if i in CC:
        x=CC[i]; r.setdefault('gt_src',{})['capcheck']='ABCDEFGH'.index(x['answer'])
        for k,v in x['res'].items(): L['cc:'+k]=lg(v)
        r['cc_text']={k:v[:600] for k,v in x.get('text',{}).items()}
    for s,x in CT.get(i,{}).items():
        r.setdefault('gt_src',{})['ct_'+s]=x['gt']
        for k,v in x['res'].items(): L[f'ct_{s}:'+k]=lg(v)
    for a,x in OM.get(i,{}).items():
        L[f'omni_a{a}']=lg(x['logits']); r[f'omni_a{a}_audio']=x['audio']; r.setdefault('gt_src',{})['omni']=x['gt']
    for a,x in OMS.get(i,{}).items(): L[f'omnismoke_a{a}']=lg(x['logits'])
    r['L']=L; r['zoom']=Z.get(i); r['kind']=KIND.get(str(i)); r['cap']=capfeat(q)
    rows.append(r)
json.dump(rows, open(OB+'/analysis_rootcause/matrix_raw.json','w'))
# gt consistency
bad=collections.Counter()
for r in rows:
    g=set(r.get('gt_src',{}).values())
    if len(g)>1: bad['inconsistent']+=1
print('rows',len(rows),'gt inconsistent',bad, 'cap feat', sum(r['cap'] is not None for r in rows))
print('cond coverage', collections.Counter(k for r in rows for k in r['L']).most_common())
