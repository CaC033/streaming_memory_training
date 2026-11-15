
import json, glob
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
r=json.loads(open(B+'/results/r123/lvb/2sriHX3PbXw.jsonl').readline())
print(list(r['lg'].keys()))
print({k:(v if not isinstance(v,(list,dict)) else type(v).__name__) for k,v in r.items()})
for f in ['r117/P1_lvb_part0.jsonl','r118/eval/L_final_lvb.jsonl','r119/eval/G_lvb.jsonl','r122/eval/L_100_lvb.jsonl']:
    L=[json.loads(l) for l in open(B+'/results/'+f)]
    q=[x for x in L if x.get('kind')=='q']
    r=q[0]
    print('##',f,len(q),[x.get('kind') for x in L if x.get('kind')!='q'])
    for k,v in r.items():
        if isinstance(v,dict): print('  ',k,'dict',{kk:(vv if not isinstance(vv,dict) else list(vv)[:8]) for kk,vv in list(v.items())[:40]})
        elif isinstance(v,list): print('  ',k,'list',len(v), v[:6])
        else: print('  ',k,repr(v)[:80])

