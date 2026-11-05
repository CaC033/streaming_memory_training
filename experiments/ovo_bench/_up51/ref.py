
import json,glob,os
q=set(int(k) for k in json.load(open('data/qsel51.json'))['q'])
ref={'A':{},'F':{}}
for pre,key in (('store_use_b0_M8192','A'),('full_use_b0_M8192','F')):
    for f in sorted(glob.glob('results/lvb_main/%s*.jsonl'%pre)+glob.glob('results/lvb_topup/%s*.jsonl'%pre)):
        if os.path.isdir(f): continue
        for l in open(f):
            try: r=json.loads(l)
            except Exception: continue
            if r.get('kind')=='q' and r.get('reading')=='main' and r['id'] in q: ref[key].setdefault(r['id'],r['logits'])
print(json.dumps(ref))

