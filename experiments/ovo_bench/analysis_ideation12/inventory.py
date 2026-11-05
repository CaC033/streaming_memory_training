
import json, glob, os, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results'
out=collections.defaultdict(lambda: collections.Counter())
for d in sorted(os.listdir(B)):
    p=os.path.join(B,d)
    if not os.path.isdir(p) or 'smoke' in d: continue
    files=[f for f in glob.glob(p+'/**/*.jsonl', recursive=True) if os.path.isfile(f)][:400]
    for f in files:
        try:
            with open(f) as fh:
                for line in fh:
                    if '"kind": "q"' not in line[:40] and '"kind":"q"' not in line[:40]: 
                        if '"logits"' not in line: continue
                    try: x=json.loads(line)
                    except: continue
                    if x.get('track','lvbench')!='lvbench': continue
                    key=(x.get('cond'), x.get('reading'), x.get('M'), x.get('score_kind'))
                    out[d][key]+=1
        except Exception as e: pass
for d,cn in out.items():
    big=[(k,v) for k,v in cn.items() if v>=1000]
    if big: print(d, big[:12])

