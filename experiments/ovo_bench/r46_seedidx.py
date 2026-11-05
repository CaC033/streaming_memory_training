
import json, math, numpy as np, glob, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
sub=json.load(open(B+'/analysis_ideation12/gate_ww/subset_lostrate.json'))
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))
def parts(qfile, nparts, vidfile=None):
    Q=[json.loads(l) for l in open(B+'/'+qfile)]; byv={}
    for x in Q: byv.setdefault(x['video_rel'],[]).append(x)
    need={v:max(nvis(x['realtime']) for x in qs) for v,qs in byv.items()}
    if vidfile:
        keep=set(l.strip() for l in open(B+'/'+vidfile) if l.strip()); need={v:n for v,n in need.items() if v in keep}
    order=sorted(need,key=lambda v:(-need[v],v)); load=[0]*nparts; assign=[[] for _ in range(nparts)]
    for v in order:
        j=int(np.argmin(load)); assign[j].append(v); load[j]+=need[v]
    return [sorted(a,key=lambda v:(-need[v],v)) for a in assign], need
A,needA=parts('data/lvb_mcq76_stream.jsonl',6)
T,needT=parts('data/lvb_full_stream.jsonl',4,'data/lvb_topup_videos.txt')
# verify against video rows in store files
def vids_in(f): return [json.loads(l)['video'] for l in open(f) if '"kind": "video"' in l]
for nm,P,pat in (('main',A,'lvb_main/store_use_b0_M8192_p%d.jsonl'),('topup',T,'lvb_topup/store_use_b0_M8192_p%d.jsonl')):
    for p in range(len(P)):
        f=B+'/results/'+pat%p; got=set(vids_in(f)); print(nm,p,len(P[p]),'match',got==set(P[p]), len(got))
SI={}; NQ={}
for v in sub:
    for nm,P in (('main',A),('topup',T)):
        for p,a in enumerate(P):
            if v in a: SI[v]=(nm,p,a.index(v))
print(len(sub), len(SI)); print(SI)
Qf=[json.loads(l) for l in open(B+'/data/lvb_full_stream.jsonl')]
c=collections.Counter(x['video_rel'] for x in Qf if x['video_rel'] in sub); print('nq',sum(c.values()))
# same questions in mcq76 vs full for main videos?
Q76=[json.loads(l) for l in open(B+'/data/lvb_mcq76_stream.jsonl')]
ids76=collections.defaultdict(set)
for x in Q76: ids76[x['video_rel']].add(x['id'])
idsF=collections.defaultdict(set)
for x in Qf: idsF[x['video_rel']].add(x['id'])
print('main vids same qids', all(ids76[v]==idsF[v] for v in sub if SI[v][0]=='main'))
needF={}
for x in Qf: needF[x['video_rel']]=max(needF.get(x['video_rel'],0),nvis(x['realtime']))
print('need same', all((needA.get(v) or needT.get(v))==needF[v] for v in sub))
print('hours', sum(needF[v] for v in sub)/3600)
json.dump({v:SI[v][2] for v in sub}, open(B+'/r46_seed_index.json','w'))
print(','.join('%s:%d'%(v,SI[v][2]) for v in sub))

