"""Check 1 (theory predictions 1, 2, 4), CPU, read-only. Inputs: results/r44 (v_*.jsonl, npz), results/r31/feat, data/lvb_full_stream.jsonl.
Outputs (this folder): c1_shares.csv (question x condition: margins, 8-layer head-mean segment shares), c1_units.csv (per question:
unit reconstruction, fraction of k16 units before the clip, embedding atypicality, readout proxy)."""
import json, glob, csv, random, os, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D=f'{B}/results/r44'
FULL=[3,7,11,15,19,23,27,31]; RESL=[15,19,23,27,31]; U=16; KS=[1,4,16,64]
rows=[]
for f in sorted(glob.glob(f'{D}/v_*.jsonl')):
    for l in open(f):
        r=json.loads(l)
        if not r.get('meta'): rows.append(r)
print('questions',len(rows),'videos',len(set(r['video'] for r in rows)))
QALL={}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x=json.loads(l); QALL[int(x['id'])]=x
sel=json.load(open(f'{B}/data/qsel44.json')); VALL=sel['videos']
byv={}
for r in rows: byv.setdefault(r['video'],[]).append(r)
# --- shares and margins
out=open('c1_shares.csv','w'); w=csv.writer(out)
w.writerow(['id','video','grp','cond','mar','marR','ok']+[f'L{L}_{s}' for L in FULL for s in ('pre','add','cne','ev','suf')])
RES={}
for r in rows:
    z=np.load(f"{D}/npz/{r['id']}.npz"); cn=list(z['cond']); amc=list(z['amcond']); am=z['am'].astype(np.float64)
    RES[r['id']]=(cn,z['res'].astype(np.float32))
    gt=int(r['gt'])
    for c,cd in r['cond'].items():
        lg=np.array(cd['lg']); lr=np.array(cd['lgR'])
        mar=lg[gt]-np.delete(lg,gt).max(); marR=lr[gt]-np.delete(lr,gt).max()
        v=[r['id'],r['video'],r['grp'],c,round(mar,4),round(marR,4),int(lg.argmax()==gt)]
        if c in amc:
            A=am[amc.index(c)].mean(1)   # (8 layers, 5 seg) head mean
            v+=[f'{x:.5g}' for x in A.reshape(-1)]
        else: v+=['']*40
        w.writerow(v)
out.close()
# --- unit reconstruction (dose44.plan), embeddings
def emb(v):
    p=f'{B}/results/r31/feat/{v}.npz'
    return np.load(p)['mean'].astype(np.float32) if os.path.exists(p) else None
uo=open('c1_units.csv','w'); w=csv.writer(uo)
w.writerow(['id','video','grp','nC','clip0','clip1','ev0','ev1','npick_rec','npick','frac_before16','frac_before64','has_emb',
            'cos_ev_vmean','typ8_ev','typ8_all','cos_ev_units64','cos_ev_units16','cos_ev_otherunits64','maxcos_ev_units64','nsim64_08',
            'ro15','ro19','ro23','rnorm15','rnorm19','rnorm23'])
miss=[]
for v,rs in byv.items():
    nC=rs[0]['nC']; excl=set(k for r in rs for k in range(r['ks'][0],r['ks'][1]+1))
    blocks=[j for j in range(nC//U) if not any(k in excl for k in range(U*j,U*j+U))]
    rnd=random.Random('dose44:'+v); pick=rnd.sample(blocks,min(KS[-1],len(blocks)))
    E=emb(v); d2v=rs[0].get('d2v'); E2=emb(d2v) if d2v else None
    if E is not None:
        mu=E.mean(0); Ec=E-mu; _,_,Vt=np.linalg.svd(Ec[::max(1,len(Ec)//3000)],full_matrices=False); P8=Vt[:8]
        typ=((Ec@P8.T)**2).sum(1)/((Ec**2).sum(1)+1e-6)
    else: miss.append(v)
    # readout proxy: clip readout (res_C - res_Q) per question; mean over the other questions of the same video
    RO={r['id']:None for r in rs}
    for r in rs:
        cn,res=RES[r['id']]; ci={c:j for j,c in enumerate(cn)}; RO[r['id']]=res[ci['C']]-res[ci['Q']]
    for r in rs:
        c0,c1=r['ks']; e0,e1=r['evk']
        fb16=np.mean([U*j<c0 for j in pick[:16]]); fb64=np.mean([U*j<c0 for j in pick[:64]])
        vals=[r['id'],v,r['grp'],nC,c0,c1,e0,e1,len(pick),r['npick'],round(float(fb16),4),round(float(fb64),4),int(E is not None)]
        if E is not None and e1<len(E):
            ev=E[e0:e1+1].mean(0); evc=ev-mu
            def cs(a,b): return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))
            u64=np.concatenate([np.arange(U*j,U*j+U) for j in pick[:64]]); u64=u64[u64<len(E)]
            u16=np.concatenate([np.arange(U*j,U*j+U) for j in pick[:16]]); u16=u16[u16<len(E)]
            um=np.stack([E[U*j:U*j+U].mean(0)-mu for j in pick[:64] if U*j+U<=len(E)])
            sims=um@evc/(np.linalg.norm(um,axis=1)*np.linalg.norm(evc)+1e-9)
            co=''
            if E2 is not None:
                co=cs(E2[u64%len(E2)].mean(0)-mu,evc)
            vals+=[cs(ev,mu),float(typ[e0:e1+1].mean()),float(typ.mean()),cs(E[u64].mean(0)-mu,evc),cs(E[u16].mean(0)-mu,evc),co,float(sims.max()),int((sims>0.8).sum())]
        else: vals+=['']*8
        oth=[RO[j['id']] for j in rs if j['id']!=r['id']]
        if oth:
            m=np.mean(oth,0); x=RO[r['id']]
            vals+=[float(x[L]@m[L]/(np.linalg.norm(x[L])*np.linalg.norm(m[L])+1e-9)) for L in range(3)]
        else: vals+=['']*3
        vals+=[float(np.linalg.norm(RO[r['id']][L])) for L in range(3)]
        w.writerow(vals)
uo.close()
print('missing emb videos',miss)
print('C1EXT_DONE')
