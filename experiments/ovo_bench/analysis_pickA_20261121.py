import os
import json,glob,collections,numpy as np
B=os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench/results'
Q={}
for f in glob.glob(B+'/r153/vmme/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': Q[x['id']]=x
for f in glob.glob(B+'/r153/vmme_b/*.jsonl'):
    for l in open(f):
        x=json.loads(l)
        if x.get('kind')=='q': Q[x['id']]['lg'].update(x['lg'])
for t in ('long','medium','short'):
    ids=[i for i in Q if Q[i]['track']==t]
    print(t, len(ids), 'gt=A', sum(Q[i]['gt']==0 for i in ids), ' '.join(f"{k}:{sum(int(np.argmax(Q[i]['lg'][k+'@o0'][:Q[i]['n_opt']]))==0 for i in ids)}" for k in ('full','Brec','Brand','r0','g0.2:X:P:own')))
