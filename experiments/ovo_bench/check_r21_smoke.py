
import json,collections,sys
def load(f):
    R=collections.defaultdict(dict)
    for l in open(f):
        d=json.loads(l)
        if d.get('kind')=='q': R[d['id']][d['reading']]=d
    return R
for b in ['lvb','ovo']:
    A=load(f'results/r21_smoke/{b}.jsonl'); Z=load(f'results/r20_smoke/{b}.jsonl')
    n=len(A); fp=sum(A[i]['main']['store_fp']==Z[i]['main']['store_fp'] for i in A if i in Z)
    dm=max(max(abs(x-y) for x,y in zip(A[i]['main']['logits'],Z[i]['main']['logits'])) for i in A if i in Z)
    dr=max(max(abs(x-y) for x,y in zip(A[i]['rec']['logits'],Z[i]['rec']['logits'])) for i in A if i in Z and 'rec' in Z[i])
    two=[(A[i]['rec']['pred']==A[i]['rec_two']['pred'], max(abs(x-y) for x,y in zip(A[i]['rec']['logits'],A[i]['rec_two']['logits']))) for i in A if 'rec_two' in A[i]]
    tf=sum(r.get('tokfix',0) for i in A for r in A[i].values())
    print(b,'q',n,'store_fp same vs r20',fp,'/',sum(i in Z for i in A),'max|main diff|',round(dm,4),'max|rec diff vs r20|',round(dr,4))
    print('  rec_two==rec pred',sum(t[0] for t in two),'/',len(two),'max|logit diff|',round(max(t[1] for t in two),4),'tokfix',tf)
    cnt=collections.Counter(k for i in A for k in A[i]); print('  readings',dict(cnt))
    for nm in ['rec','rec_two','rec_rs','rec_so','other','other_two','other_rs','other_so','rec_m','rec_m_rs','notime','tidx','oldh','newh','shuf']:
        s=[i for i in A if nm in A[i]]
        if s: print(f'  {nm:9s} n={len(s):3d} acc={100*sum(A[i][nm]["correct"] for i in s)/len(s):5.1f} main={100*sum(A[i]["main"]["correct"] for i in s)/len(s):5.1f} ntext={sum(A[i][nm]["n_text"] for i in s)/len(s):6.0f} nread_max={max(A[i][nm]["n_read"] for i in s)} changed={sum(A[i][nm]["pred"]!=A[i]["main"]["pred"] for i in s)}')
