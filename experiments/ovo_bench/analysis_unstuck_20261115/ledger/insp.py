
import json, glob, os, sys
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def short(v, d=0):
    if isinstance(v, dict):
        if d>=2: return '{%d keys: %s}'%(len(v), list(v)[:6])
        return '{'+', '.join('%s: %s'%(k, short(x,d+1)) for k,x in list(v.items())[:14])+(' ...+%d'%(len(v)-14) if len(v)>14 else '')+'}'
    if isinstance(v, list):
        return '[len %d: %s]'%(len(v), short(v[0],d+1) if v else '')
    s=repr(v); return s[:50]
pats=['r68/v','r71/v','r75/v','r79/v','r100/s1lvb','r101/ab','r103/*','r104/lvb_warm','r106/lvb','r107/lvb','r111/lvb','r116/lvb','r123/lvb','r66/v','r70/v']
for p in pats:
    for d in sorted(glob.glob(B+'/results/'+p)):
        fs=sorted(glob.glob(d+'/*.jsonl'))
        if not fs: continue
        n=0
        for f in fs: n+=sum(1 for _ in open(f))
        r=json.loads(open(fs[0]).readline())
        print('##',d.replace(B+'/results/',''),'files',len(fs),'rows',n)
        print('   ',short(r)[:1500])
for f in ['r117/P1_lvb_part0.jsonl','r118/eval/L_final_lvb.jsonl','r119/eval/G_lvb.jsonl','r122/eval/L_100_lvb.jsonl']:
    for g in glob.glob(B+'/results/'+f):
        r=json.loads(open(g).readline()); print('##',f, sum(1 for _ in open(g))); print('   ',short(r)[:1500])

