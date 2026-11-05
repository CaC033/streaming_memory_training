
import json,glob,os,collections
B="results/"
def show(f,n=2):
    try:
        rows=[json.loads(l) for l in open(f)][:400]
    except Exception as e:
        print(f,'ERR',e);return
    kinds=collections.Counter(r.get('kind') for r in rows)
    print('==',f,len(rows),dict(kinds))
    seen=set()
    for r in rows:
        k=r.get('kind')
        if k in seen: continue
        seen.add(k)
        print('  kind',k, {kk:(str(v)[:60]) for kk,v in r.items()})
for f in ["lvb_main/store_use_b0_M8192_p0.jsonl","lvb_main/random_use_b0_M8192_p0.jsonl","lvb_main/deltas_use_b4_M8192_p0.jsonl","lvb_main/window_use_b0_M8192_p0.jsonl"]:
    show(B+f)
print(sorted(set(os.path.basename(x).rsplit('_p',1)[0] for x in glob.glob(B+'lvb_abl/*'))))
print(sorted(set(os.path.basename(x).rsplit('_p',1)[0] for x in glob.glob(B+'lvb16k/*'))))
print(sorted(set(os.path.basename(x).rsplit('_p',1)[0] for x in glob.glob(B+'lvb_unfreeze/*'))))

