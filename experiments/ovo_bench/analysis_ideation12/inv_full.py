
import json, glob, os, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
for base in ['ovo_bench/results','memory_splice/results','lvu_oracle_ecbench/results']:
    P=os.path.join(B,base)
    if not os.path.isdir(P): continue
    for d in sorted(os.listdir(P)):
        p=os.path.join(P,d)
        if not os.path.isdir(p) or 'smoke' in d: continue
        cn=collections.Counter(); ids=set()
        for f in [f for f in glob.glob(p+'/**/*.jsonl', recursive=True) if os.path.isfile(f)][:300]:
            for line in open(f, errors='ignore'):
                if '"logits"' not in line and '"correct"' not in line: continue
                try: x=json.loads(line)
                except: continue
                c=str(x.get('cond'))+'/'+str(x.get('reading') or x.get('arm') or x.get('mode') or x.get('condition'))
                if any(k in c.lower() for k in ['full','evid','oracle','allkv','gt']):
                    cn[c]+=1; ids.add(x.get('id') or x.get('qid'))
        if cn: print(base, d, dict(cn.most_common(8)), 'ids', len(ids))

