
import json, glob, numpy as np, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QA={x['id']:x for x in map(json.loads,open(f'{B}/data/lvb_full_stream.jsonl'))}
for tag in ('r107/lvb','r106/lvb','r104/lvb_warm'):
    acc=collections.defaultdict(lambda: np.zeros(4,int)); pred=collections.defaultdict(lambda: np.zeros(4,int)); n=np.zeros(4,int)
    fs=glob.glob(f'{B}/results/{tag}/*.jsonl')
    for f in fs:
        for r in map(json.loads,open(f)):
            if r['kind']!='q': continue
            g=QA[r['id']]['gt']; n[g]+=1
            for k in ('carved_none','own','other'):
                if k in r['lg']: p=int(np.argmax(r['lg'][k])); pred[k][p]+=1; acc[k][g]+=int(p==g)
    print(tag, len(fs), 'gt', n.tolist(), {k:(acc[k].tolist(),pred[k].tolist()) for k in acc})
qf=json.load(open(f'{B}/data/vmt/qa_final.json')); qid={x['id']:x for x in qf}
for fn in ('streams_train_askall.json','streams_train_extra.json','streams_val2.json'):
    S=json.load(open(f'{B}/data/vmt/{fn}')); c=collections.Counter(); w=0
    for s in S:
        for q in s['qs']:
            if q['fmt']=='mc': c[qid[q['id']]['gt']]+=1; w+=q['whole']
    print(fn, sorted(c.items()), 'whole', w)

