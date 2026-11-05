
import json,glob
R='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/results/r47'
bad=0;n=0;ex=None;nt=set()
for f in glob.glob(R+'/p*.jsonl'):
    for l in open(f):
        d=json.loads(l)
        if d.get('kind')!='q': continue
        if d['reading']=='b':
            n+=1
            if d['n_read']!=d['n_total']-d['n_anchor_tok']: bad+=1; ex=(d['id'],d['n_read'],d['n_total'],d['n_anchor_tok'])
        if d['reading']=='a': nt.add(d['n_total']==d['n_read'])
print('b rows',n,'n_read != n_total-anchor_tok:',bad,ex,' a n_read==n_total:',nt)
