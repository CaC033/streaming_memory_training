
import json, re, collections, numpy as np
np.random.seed(0)
E='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
rows={r['id']:r for r in json.load(open(E+'/analysis_ideation12/err_rows.json'))}
Q={}
for line in open(E+'/data/lvb_full_stream.jsonl'):
    d=json.loads(line); Q[d['id']]=d
def cat(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return '0 noise'
    if r['F']==1: return '1 memory lost'
    if r['EV'] is None: return '2? unknown'
    return '2a distracted' if r['EV']==1 else '2b cannot'
TIME=re.compile(r'\b\d{1,2}:\d{2}\b')
ORD=re.compile(r'\b(first|second|third|fourth|fifth|last|final|\d+(st|nd|rd|th))\b', re.I)
REL=re.compile(r'\b(after|before|when|while|during|following|then|next|previous|prior|beginning|end of|at the start|at the end)\b', re.I)
tab=collections.defaultdict(lambda: collections.Counter())
for i,r in rows.items():
    q=Q[i]['question']; c=cat(r)
    t=bool(TIME.search(q)); o=bool(ORD.search(q)); l=bool(REL.search(q))
    tab[c]['n']+=1; tab[c]['time']+=t; tab[c]['ordinal']+=o; tab[c]['relative']+=l; tab[c]['any']+=(t or o or l)
for c in sorted(tab):
    n=tab[c]['n']; print(f"{c:16s} n={n:4d}  time {tab[c]['time']/n:.2f}  ordinal {tab[c]['ordinal']/n:.2f}  before/after/when {tab[c]['relative']/n:.2f}  any {tab[c]['any']/n:.2f}")
# within the 1114 with EV: P(evidence-only right but full wrong | needs localisation) vs not
sub=[r for r in rows.values() if r['EV'] is not None and r['F'] is not None]
for name,f in [('time',TIME),('ordinal',ORD),('relative',REL)]:
    a=[r for r in sub if f.search(Q[r['id']]['question'])]; b=[r for r in sub if not f.search(Q[r['id']]['question'])]
    rate=lambda s: np.mean([ (x['EV']==1 and x['F']==0) for x in s])
    print(f"P(clip right & full wrong | {name} ref) = {rate(a):.3f} (n={len(a)})  vs without {rate(b):.3f} (n={len(b)})")

