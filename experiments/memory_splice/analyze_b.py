
import json,glob,random,csv
L="ABCDE"
def load(d):
    R={}
    for f in glob.glob(f"results/{d}/*.jsonl"):
        for l in open(f):
            x=json.loads(l); R[x["qid"]]=x
    return R
M={k:load(k) for k in ["base","mem_real","mem_blackev","blackmodel_real"]}
qids=sorted(set.intersection(*[set(v) for v in M.values()]))
def ok(lp,a): return float(max(range(5),key=lambda i:lp[i])==L.index(a))
B=M["base"]
filt=[q for q in qids if ok(B[q]["res"]["text_only"],B[q]["answer"])==0 and ok(B[q]["res"]["evidence_only"],B[q]["answer"])==1]
print("n",len(qids),"filtered",len(filt))
for k,R in M.items():
    print(k,"text_only %.3f evidence_only %.3f"%(sum(ok(R[q]["res"]["text_only"],R[q]["answer"]) for q in qids)/len(qids),sum(ok(R[q]["res"]["evidence_only"],R[q]["answer"]) for q in qids)/len(qids)))
D=["0","30","60","120","240","480"]
rows=[]
def cell(R,q,d,c):
    r=R[q]["res"].get(d,{}); return None if c not in r else ok(r[c],R[q]["answer"])
for sub,QS in [("all",qids),("filtered",filt)]:
  for W in [2048,4096,8192]:
    for k,R in M.items():
      for c in ["full",f"win{W}_carry",f"win{W}_reset"]:
        accs=[]
        for d in D:
            v=[cell(R,q,d,c) for q in QS]; v=[x for x in v if x is not None]
            accs.append(sum(v)/len(v) if v else float("nan"))
        # pooled over evicted (ev_in==0)
        pv=[cell(R,q,d,c) for q in QS for d in D if R[q]["res"].get(d,{}).get(f"win{W}_ev_in",1)==0]
        pv=[x for x in pv if x is not None]
        rows.append([sub,W,k,c.split("_")[-1] if "win" in c else "full"]+["%.3f"%a for a in accs]+[("%.3f"%(sum(pv)/len(pv))) if pv else "na",len(pv)])
w=csv.writer(open("results/optionB_compare.csv","w")); w.writerow(["subset","window","model","condition"]+["d"+d for d in D]+["pooled_evicted","n_pooled"]); w.writerows(rows)
for r in rows:
    if r[3]!="full" or r[1]==4096: print(*r)
# paired bootstrap on evicted pairs, by question cluster
random.seed(0)
def diff(QS,W,A,ca,Bm,cb):
    per={}
    for q in QS:
        xs=[]
        for d in D:
            if M[A][q]["res"].get(d,{}).get(f"win{W}_ev_in",1)==0:
                a=cell(M[A],q,d,ca); b=cell(M[Bm],q,d,cb)
                if a is not None and b is not None: xs.append(a-b)
        if xs: per[q]=xs
    ks=list(per)
    if not ks: return "na"
    
    m=lambda s: sum(sum(per[q]) for q in s)/sum(len(per[q]) for q in s)
    bs=sorted(m(random.choices(ks,k=len(ks))) for _ in range(2000))
    return "%+.3f [%+.3f, %+.3f]"%(m(ks),bs[50],bs[1949])
print("--- paired differences, evicted positions pooled")
for sub,QS in [("all",qids),("filtered",filt)]:
  for W in [2048,4096,8192]:
    cw,rw=f"win{W}_carry",f"win{W}_reset"
    print(sub,W,
      "| trained carry-reset",diff(QS,W,"mem_real",cw,"mem_real",rw),
      "| trained real-black ev (carry)",diff(QS,W,"mem_real",cw,"mem_blackev",cw),
      "| trained vs control model (carry)",diff(QS,W,"mem_real",cw,"blackmodel_real",cw),
      "| trained vs base (carry)",diff(QS,W,"mem_real",cw,"base",cw),
      "| control carry-reset",diff(QS,W,"blackmodel_real",cw,"blackmodel_real",rw),
      "| base carry-reset",diff(QS,W,"base",cw,"base",rw))

print("=== fully evicted: reset logits identical between real and black evidence (same trained model)")
def fully(q,d,W):
    a=M["mem_real"][q]["res"].get(d,{}).get(f"win{W}_reset"); b=M["mem_blackev"][q]["res"].get(d,{}).get(f"win{W}_reset")
    return a is not None and b is not None and max(abs(x-y) for x,y in zip(a,b))<0.05
def diff2(QS,W,A,ca,Bm,cb):
    per={}
    for q in QS:
        xs=[cell(M[A],q,d,ca)-cell(M[Bm],q,d,cb) for d in D if fully(q,d,W) and cell(M[A],q,d,ca) is not None and cell(M[Bm],q,d,cb) is not None]
        if xs: per[q]=xs
    ks=list(per)
    if not ks: return "na"
    m=lambda s: sum(sum(per[q]) for q in s)/sum(len(per[q]) for q in s)
    bs=sorted(m(random.choices(ks,k=len(ks))) for _ in range(2000))
    return "%+.3f [%+.3f,%+.3f]"%(m(ks),bs[50],bs[1949])
def acc2(QS,W,A,c):
    v=[cell(M[A],q,d,c) for q in QS for d in D if fully(q,d,W)]; v=[x for x in v if x is not None]
    return "%.3f"%(sum(v)/len(v)) if v else "na", len(v)
out=[]
for sub,QS in [("all",qids),("filtered",filt)]:
  for W in [2048,4096,8192]:
    cw,rw=f"win{W}_carry",f"win{W}_reset"
    n_ev0=sum(1 for q in QS for d in D if M["mem_real"][q]["res"].get(d,{}).get(f"win{W}_ev_in",1)==0)
    accs={f"{m}|{c}":acc2(QS,W,m,c)[0] for m in M for c in ["full",cw,rw]}
    print(sub,W,"n fully",acc2(QS,W,"mem_real",cw)[1],"of partial-or-full",n_ev0)
    print("  acc",accs)
    dd=dict(trained_carry_minus_reset=diff2(QS,W,"mem_real",cw,"mem_real",rw),
      trained_real_minus_black_evidence=diff2(QS,W,"mem_real",cw,"mem_blackev",cw),
      trained_minus_control_model=diff2(QS,W,"mem_real",cw,"blackmodel_real",cw),
      trained_minus_untrained=diff2(QS,W,"mem_real",cw,"base",cw),
      control_carry_minus_reset=diff2(QS,W,"blackmodel_real",cw,"blackmodel_real",rw),
      untrained_carry_minus_reset=diff2(QS,W,"base",cw,"base",rw),
      trained_reset_minus_black_reset=diff2(QS,W,"mem_real",rw,"mem_blackev",rw))
    print("  diff",dd)
    out.append(dict(subset=sub,window=W,n=acc2(QS,W,"mem_real",cw)[1],**accs,**dd))
json.dump(out,open("results/optionB_fully_evicted.json","w"))
