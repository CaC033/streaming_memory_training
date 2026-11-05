# state-swap readings restricted to difficulty 1 (r28 = ovo-28, lvb_stateswap = ovo-08); zero GPU
import os; exec(open('d1_common.py').read())
def loadr(pat, key='reading'):
    D=collections.defaultdict(dict)
    for f in glob.glob(pat):
        if not os.path.isfile(f): continue
        for l in open(f):
            x=json.loads(l)
            if 'logits' not in x: continue
            D[x[key]][int(x['id'])]=(x['video'],int(x['correct']))
    return D
for nm,pat,base in (('ovo-28 r28',OB+'/results/r28/answer_p*.jsonl','end_state'),('ovo-08 stateswap',OB+'/results/lvb_stateswap/stateswap_store_use_M8192_p*.jsonl','main')):
    D=loadr(pat); P('\n##',nm,{k:len(v) for k,v in D.items()})
    ids=sorted(D[base]); cnt=collections.Counter(BK.get(i) for i in ids); P('buckets in subset',dict(cnt))
    for arm in D:
        if arm==base: continue
        for grp in ('D1','A_right','D2'):
            U=[(D[base][i][0], D[arm][i][1]-D[base][i][1]) for i in ids if BK.get(i)==grp and i in D[arm]]
            if not U: continue
            up=sum(1 for _,x in U if x>0); dn=sum(1 for _,x in U if x<0)
            P('  %-28s %-8s n=%3d  base acc %.3f  diff %s  (+%d / -%d)'%(arm,grp,len(U),mean([D[base][i][1] for i in ids if BK.get(i)==grp and i in D[arm]]),f1(vboot(U,mean)),up,dn))
