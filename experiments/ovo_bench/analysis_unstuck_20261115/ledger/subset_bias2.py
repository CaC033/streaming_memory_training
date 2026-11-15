
import json, collections, glob
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
sel=set(json.load(open(B+'/data/qsel51.json'))['videos'])
qv={}
for l in open(B+'/data/lvb_full_stream.jsonl'):
    r=json.loads(l)
    if 'id' in r and 'video' in r: qv[str(r['id'])]=r['video']
print('lvb_full_stream rows with id',len(qv),'videos',len(set(qv.values())))
for nm in ('qsel38_full.json','qsel40_full.json'):
    d=json.load(open(B+'/data/'+nm)); q=d['q']
    print(nm,'videos',len(d['videos']),'q',len(q),'videos in sel51:',len(set(d['videos'])&sel), collections.Counter(v['grp'] for v in q.values()))
    a=collections.Counter(); b=collections.Counter()
    for k,v in q.items():
        vid=qv.get(k)
        (a if vid in sel else b)[v['grp']]+=1
    print('   in 20 videos:',dict(a),'| outside:',dict(b))

