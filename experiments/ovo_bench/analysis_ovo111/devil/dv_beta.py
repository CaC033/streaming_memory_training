
import json, glob, numpy as np, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R=f'{B}/results/r111/train'
QF={x['id']:x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}; QL={x['id']:x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
VS={s['target']:s for s in json.load(open(f'{B}/data/vmt/streams_val2.json'))}
def load(d):
    rows=[json.loads(l) for f in sorted(glob.glob(f'{d}/*.jsonl')) for l in open(f)]
    return {(r.get('target',r.get('video')),r['id']):r for r in rows if r['kind']=='q'}
def isl(op): L=[len(o) for o in op]; return np.array([l==max(L) for l in L],float)
def acc(Q,ids,k,ops,beta):
    return sum(int(np.argmax(np.array(Q[i]['lg'][k])+beta*isl(ops(i)))==Q[i]['gt']) for i in ids)
V=load(f'{R}/val_step150'); ids=sorted(V); opv=lambda i: QF[i[1]]['options']
L=load(f'{B}/results/r111/lvb'); lid=sorted(L); opl=lambda i: QL[i[1]]['options']
BETAS=[0,0.25,0.5,0.75,1.0,1.25,1.5,2.0]
print('## fixed bonus beta on the longest option(s), added to logits of a read')
for k in ('none_2048','own_2048','other_2048','none_8192','own_8192','other_8192','del_none_2048','del_own_2048'):
    print('  VM',k,' '.join(f'b{b}:{acc(V,ids,k,opv,b)}' for b in BETAS))
for k in ('carved_none','own','other','masked_none','masked_own','masked_other'):
    print('  LVB',k,' '.join(f'b{b}:{acc(L,lid,k,opl,b)}' for b in BETAS))
# leave-one-stream-out beta fitted on VM none_2048 -> own_2048 count; transfer to LVBench
vid=np.array([i[0] for i in ids]); tot=0; bs=[]
for v in sorted(set(vid)):
    tr=[i for i in ids if i[0]!=v]; te=[i for i in ids if i[0]==v]
    b=max(BETAS,key=lambda b: acc(V,tr,'none_2048',opv,b)); bs.append(b); tot+=acc(V,te,'none_2048',opv,b)
print('VM none_2048 + beta fitted leaving the stream out:',tot,'betas',collections.Counter(bs))
bv=max(BETAS,key=lambda b: acc(V,ids,'none_2048',opv,b)); print('beta fitted on all VM none_2048:',bv,'-> VM',acc(V,ids,'none_2048',opv,bv),'| LVB carved_none',acc(L,lid,'carved_none',opl,0),'->',acc(L,lid,'carved_none',opl,bv),'| LVB masked_none',acc(L,lid,'masked_none',opl,0),'->',acc(L,lid,'masked_none',opl,bv))
print('\n## own-other (2K keep, VM val150) by partner source match')
for same in (True,False):
    m=[i for i in ids if (VS[i[0]]['source']==VS[VS[i[0]]['partner']]['source'])==same]
    o=sum(int(np.argmax(V[i]['lg']['own_2048'])==V[i]['gt']) for i in m); x=sum(int(np.argmax(V[i]['lg']['other_2048'])==V[i]['gt']) for i in m); n=sum(int(np.argmax(V[i]['lg']['none_2048'])==V[i]['gt']) for i in m)
    print('  same source' if same else '  cross source','rows',len(m),'none',n,'own',o,'other',x)

