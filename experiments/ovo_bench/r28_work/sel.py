import json, collections
Q=[json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
V=[l.strip() for l in open('data/lvb_stateswap_videos.txt') if l.strip()]
byv=collections.defaultdict(list)
for x in Q: byv[x['video_rel']].append(x)
cnt={v:sum(x['ev_a'] is not None and x['ev_b'] is not None for x in byv[v]) for v in V}
sel=sorted(V,key=lambda v:-cnt[v])[:12]
print('counts all30', sorted(cnt.values(),reverse=True))
for v in sel: print(v, cnt[v], len(byv[v]), byv[v][0]['duration'], set(x['realtime']==x['duration'] for x in byv[v]))
print('total ev q', sum(cnt[v] for v in sel), 'total dur', sum(byv[v][0]['duration'] for v in sel))
open('r28_work/videos12.txt','w').write('\n'.join(sel)+'\n')
# ovo-08 timing
import glob
for f in sorted(glob.glob('results/lvb_stateswap/stateswap_*.jsonl')):
    for l in open(f):
        r=json.loads(l)
        if r.get('kind')=='video' and r['video'] in sel: print('t',r['video'],r['chunks'],r['sec_per_chunk'],r['mem_GB'])
