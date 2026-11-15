
import json, glob, numpy as np, csv, itertools
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; RS=B+'/results/'
def load(pat,key):
    out={}
    fs=sorted(glob.glob(RS+pat+'/*.jsonl')) if '*' not in pat and not pat.endswith('.jsonl') else sorted(glob.glob(RS+pat))
    for f in fs:
        for l in open(f):
            r=json.loads(l)
            if r.get('kind')!='q': continue
            lg=r['lg'] if 'lg' in r else {k:v['lg'] for k,v in r['R'].items()}
            if key in lg: out[r['id']]=(np.array(lg[key],float),r['gt'])
    return out
def cmp(group,title):
    print('##',title)
    D={n:load(p,k) for n,p,k in group}
    for n,d in D.items(): print('   %-28s right %d / %d'%(n,sum(int(x.argmax()==g) for x,g in d.values()),len(d)))
    flips=[];dr=[];mx=[]
    for a,b in itertools.combinations(D,2):
        ids=set(D[a])&set(D[b]); f=sum(int(D[a][i][0].argmax()!=D[b][i][0].argmax()) for i in ids)
        ra=sum(int(D[a][i][0].argmax()==D[a][i][1]) for i in ids); rb=sum(int(D[b][i][0].argmax()==D[b][i][1]) for i in ids)
        flips.append(f); dr.append(abs(ra-rb)); mx.append(max(float(np.abs(D[a][i][0]-D[b][i][0]).max()) for i in ids))
    print('   pairs %d | questions whose chosen letter differs: min %d median %.0f max %d | |right diff|: median %.0f max %d | max letter-score diff %.2f'%(len(flips),min(flips),np.median(flips),max(flips),np.median(dr),max(dr),max(mx)))
cmp([('r104 carved_none','r104/lvb_warm','carved_none'),('r106 carved_none','r106/lvb','carved_none'),('r107 carved_none','r107/lvb','carved_none'),('r111 carved_none','r111/lvb','carved_none'),('r113 carved_none','r113/lvb','carved_none'),('r116 carved_none','r116/lvb','carved_none'),('r123 r0@o0','r123/lvb','r0@o0'),('r123b r0@o0','r123/lvb_b','r0@o0')],'2B detail store, segment budget carved, no section read: same weights, 8 jobs')
cmp([('r100 b1','r100/s1lvb','b1'),('r103 b1','r103/e3/Qwen3.5-2B','b1'),('r104 base','r104/lvb_warm','base'),('r106 base','r106/lvb','base'),('r107 base','r107/lvb','base'),('r111 base','r111/lvb','base')],'2B detail store, no carve (B1-like): same weights, 6 jobs')
cmp([('r100 full','r100/s1lvb','full'),('r103 full','r103/e3/Qwen3.5-2B','full')],'2B full KV: 2 jobs')
cmp([('r100 qonly','r100/s1lvb','qonly'),('r104','r104/lvb_warm','qonly'),('r106','r106/lvb','qonly'),('r107','r107/lvb','qonly'),('r111','r111/lvb','qonly'),('r116','r116/lvb','qonly')],'2B question only at stream-end position: 6 jobs')
cmp([('r118 L own','r118/eval/L_final_lvb.jsonl','own@o0'),('r118 L rep own','r118/eval/L_final_rep_lvb.jsonl','own@o0'),('r122 L_100 own (retrained, same seed)','r122/eval/L_100_lvb.jsonl','own@o0')],'ovo-118 evidence segment read: same checkpoint in 2 jobs + retrain with same seed')
cmp([('r84 C0','r84/v','C0'),('r85 C0','r85/lvb/v','C0'),('r86 c0','r86/v','c0'),('r88 base','r88/v','base'),('r89 base','r89/v','base'),('r71 C0','r71/v','C0'),('r68 C0','r68/v','C0'),('r79 B8192','r79/v','B8192')],'9B bases (r84-r89: B1 base; r68/r71 C0 and r79 B8192: per-head 8-layer average)')
# interval widths of paired differences on the 314 set
P=list(csv.DictReader(open('rescore_pairs.csv')))
hw=[(float(r['raw_hi'])-float(r['raw_lo']))/2 for r in P if r['model'] in('2B','9B') and r['raw_diff']!='']
oo=[(float(r['raw_hi'])-float(r['raw_lo']))/2 for r in P if r['model']=='2B' and ('own' in r['a'] and ('other' in r['b'] or 'oth' in r['b']))]
vr=[(float(r['raw_hi'])-float(r['raw_lo']))/2 for r in P if r['set'] in('r104/lvb_warm','r106/lvb','r107/lvb','r111/lvb','r116/lvb','r123/lvb') and r['b'] in('carved_none','r0') and 'masked' not in r['a'] and r['a'] not in ('qonly','base')]
print('half-width of 95%% CI of paired differences (questions, 314-q set): all pairs n=%d median %.1f (10-90%%: %.1f-%.1f) | own-other pairs 2B n=%d median %.1f | segments+detail minus detail alone n=%d median %.1f'%(len(hw),np.median(hw),np.percentile(hw,10),np.percentile(hw,90),len(oo),np.median(oo),len(vr),np.median(vr)))
hw4=[(float(r['avg_hi'])-float(r['avg_lo']))/2 for r in P if r['avg_diff']!='']
print('same for 4-order ensemble scoring: n=%d median %.1f'%(len(hw4),np.median(hw4)))

