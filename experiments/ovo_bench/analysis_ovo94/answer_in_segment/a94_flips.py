
import json, glob, numpy as np, pandas as pd
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
OD=B+'/analysis_ovo94/answer_in_segment'
Q={}
for l in open(B+'/data/lvb_full_stream.jsonl'):
    d=json.loads(l); Q[int(d['id'])]=d
KEEP={'r88':['base','A','B'],'r89':['base','1024_none','1024_all','1024_other','512_none','512_all','512_off3','256_none','256_all'],'r93':['none','r1','r4','r5']}
rows={}
for job,ks in KEEP.items():
    for f in glob.glob(f'{B}/results/{job}/v/*.jsonl'):
        for l in open(f):
            d=json.loads(l)
            if d.get('kind')!='q': continue
            r=rows.setdefault(int(d['id']),{'qid':int(d['id'])})
            for k in ks:
                s=np.array(d['lg'][k]); w=np.delete(s,d['gt'])
                r[f'{job}_{k}']=int(s.argmax()==d['gt']); r[f'{job}_{k}_m']=round(float(s[d['gt']]-w.max()),3)
            if job=='r88' and 'ev_share' in d: r['r88_evshare']=json.dumps(d['ev_share'])[:400]
df=pd.DataFrame(rows.values())
df['question']=[Q[q]['question'] for q in df.qid]; df['options']=[Q[q]['options'] for q in df.qid]
df.to_csv(OD+'/flips_perq.csv',index=False); print(df.shape); print(df.filter(regex='^r(88|89|93)_[^m]*$').sum().to_dict())
