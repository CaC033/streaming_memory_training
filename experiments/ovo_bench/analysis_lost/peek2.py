
import json,glob,os,collections
B="results/"
def first(f,cond=None):
    for l in open(f):
        r=json.loads(l)
        if r.get('kind')=='q' or 'correct' in r:
            return r
for f in ["lvb_abl/store_use_nogroup_M8192_p0.jsonl","lvb_abl/random_redraw_M8192_p0.jsonl","lvb16k/store_use_b0_M16384_p0.jsonl","lvb16k/store_drift_b4_M16384_p0.jsonl","lvb_main/store_drift_b4_M8192_p0.jsonl","lvb_unfreeze/p0.jsonl"]:
    r=first(B+f); print('==',f); print({k:str(v)[:50] for k,v in r.items()})
    rd=collections.Counter()
    for l in open(B+f):
        x=json.loads(l)
        if x.get('kind')=='q': rd[(x.get('cond'),x.get('reading'))]+=1
    print(rd)
fs=sorted(glob.glob(B+'lvb_sem/*'))[:30]; print([os.path.basename(x) for x in fs])
rd=collections.Counter(); ex={}
for f in glob.glob(B+'lvb_sem/*.jsonl'):
    if os.path.isdir(f): continue
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q':
            k=(x.get('cond'),x.get('reading')); rd[k]+=1; ex.setdefault(k,x)
print(rd)
k=[k for k in ex if k[1]=='boost_oracle'][0]; print({kk:str(v)[:60] for kk,v in ex[k].items()})
j=json.load(open(B+'lvb_kvcodec/f8DKD78BrQA.json')); print(type(j), list(j.keys())[:50] if isinstance(j,dict) else len(j))
for kk,v in (j.items() if isinstance(j,dict) else []):
    print(kk, str(v)[:150])

