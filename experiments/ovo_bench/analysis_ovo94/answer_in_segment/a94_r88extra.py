
import json, glob, numpy as np, pandas as pd
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
rows=[]
for f in glob.glob(f'{B}/results/r88/v/*.jsonl'):
    for l in open(f):
        d=json.loads(l)
        if d.get('kind')!='q': continue
        r={'qid':int(d['id'])}
        for k in ['F','E0','E1','E2','E3','E4','C','D','Dq']:
            s=np.array(d['lg'][k]); w=np.delete(s,d['gt']); r['r88_'+k]=int(s.argmax()==d['gt']); r['r88_'+k+'_m']=round(float(s[d['gt']]-w.max()),3)
        sel=d.get('sel',{}); r['selF']=json.dumps(sel.get('F')) if isinstance(sel,dict) else ''
        rows.append(r)
pd.DataFrame(rows).to_csv(B+'/analysis_ovo94/answer_in_segment/r88_extra.csv',index=False); print(len(rows))
