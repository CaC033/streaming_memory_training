
import json, math, collections, re
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
sub=json.load(open(B+'/analysis_ideation12/gate_ww/subset_lostrate.json'))
ww={d['id']:d for d in json.load(open(B+'/analysis_ideation12/gate_ww/ww_rows.json'))}
Q=[json.loads(l) for l in open(B+'/data/lvb_full_stream.jsonl')]
CLK=r"\b\d{1,2}:\d{2}(:\d{2})?\b"
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))
st=collections.defaultdict(lambda:[0,0,0,0,0])
ex=[]
for x in Q:
    v=x['video_rel']
    if v not in sub: continue
    s=st[v]; s[0]=max(s[0],nvis(x['realtime'])); s[1]+=1; d=ww[x['id']]; s[2]+=d['clock']; s[3]+=d['qclk']; s[4]+=d['clock'] and d['bk'].startswith('lost')
    if d['qclk'] and len(ex)<12: ex.append((x['id'],re.search(CLK,x['question']).group(0),x['realtime'],x.get('ev_a'),x.get('ev_b'),x['question'][:80]))
for v in sorted(st,key=lambda v:st[v][0]): print(v, st[v])
print('tot', [sum(s[i] for s in st.values()) for i in range(5)])
for e in ex: print(e)

