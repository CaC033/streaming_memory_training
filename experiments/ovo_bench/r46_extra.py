
import json, glob, collections, numpy as np
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
ww={d['id']:d for d in json.load(open(B+'/analysis_ideation12/gate_ww/ww_rows.json'))}
R=collections.defaultdict(dict)
for f in glob.glob(B+'/results/r46/p*.jsonl'):
    for l in open(f):
        r=json.loads(l)
        if r.get('kind')=='q': R[r['id']][r['reading']]=r
def flips(pop,x,y):
    c=collections.Counter((R[i][x]['correct'],R[i][y]['correct']) for i in pop)
    return 'both %d only-%s %d only-%s %d neither %d'%(c[(1,1)],x,c[(1,0)],y,c[(0,1)],c[(0,0)])
CL=[i for i in R if ww[i]['clock']]; NC=[i for i in R if not ww[i]['clock']]
for nm,pop in (('clock',CL),('non-clock',NC)):
    for x,y in (('a','b'),('c','b'),('d','b'),('a','c'),('a','d'),('a','a_stream')):
        print(nm, x,'vs',y, flips(pop,x,y))
# noise floor: margin |a - a_stream|
for nm,pop in (('clock',CL),('non-clock',NC)):
    d=[abs(R[i]['a']['margin']-R[i]['a_stream']['margin']) for i in pop]
    print(nm,'|margin a - as-streamed| mean %.3f median %.3f'%(np.mean(d),np.median(d)))
# where do c and a agree? c gain over b vs shift size
cb=[(R[i]['c']['margin']-R[i]['b']['margin'], R[i]['a']['margin']-R[i]['b']['margin'], R[i]['c'].get('mean_abs_shift_s')) for i in CL]
cb=np.array(cb,float); print('clock: mean(c-b) %.3f mean(a-b) %.3f; corr(a-b, c-b) %.2f; mean shuffle shift s %.0f'%(cb[:,0].mean(),cb[:,1].mean(),np.corrcoef(cb[:,0],cb[:,1])[0,1],cb[:,2].mean()))
# clock in question only vs option-only
for nm,pop in (('time in question',[i for i in CL if ww[i]['qclk']]),('time only in options',[i for i in CL if not ww[i]['qclk']])):
    print(nm,len(pop),'a-b right',sum(R[i]['a']['correct']-R[i]['b']['correct'] for i in pop),'c-b right',sum(R[i]['c']['correct']-R[i]['b']['correct'] for i in pop))

