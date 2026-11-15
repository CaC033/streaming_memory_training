
import json, glob, os
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; RS=B+'/results/'
def meta(pat):
    out=[]
    for f in sorted(glob.glob(RS+pat))[:3]:
        for l in open(f):
            r=json.loads(l)
            if r.get('kind')!='q':
                out.append({k:(v if not isinstance(v,(list,dict)) else (str(v)[:150])) for k,v in r.items() if k in ('kind','ckpt','gpu','job','lora','arms','init','M','MBUD','budget','G','nT','args','steps','step','seed','sec','model','n_sec','carve','ncap','gate')})
                break
    return out
for p in ['r100/s1lvb/*.jsonl','r104/lvb_warm/*.jsonl','r106/lvb/*.jsonl','r107/lvb/*.jsonl','r111/lvb/*.jsonl','r116/lvb/*.jsonl','r123/lvb/*.jsonl','r118/eval/L_final_lvb.jsonl','r119/eval/G_lvb.jsonl','r122/eval/L_100_lvb.jsonl','r79/v/*.jsonl','r71/v/*.jsonl']:
    print(p, meta(p)[:1])
def lastlog(f,n=1):
    L=open(RS+f).read().strip().split('\n'); 
    return len(L), L[-1][:300]
for f in ['r104/warm/log.jsonl','r106/train/log.jsonl','r107/train_qw/log.jsonl','r111/train/log.jsonl','r118/L/log.jsonl','r118/PL/log.jsonl','r122/L_100/log.jsonl','r119/G/log.jsonl']:
    try: print(f, lastlog(f))
    except Exception as e: print(f,'ERR',e, [os.path.basename(x) for x in glob.glob(RS+os.path.dirname(f)+'/*')][:12])

