
import json, collections
B='/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
R=collections.defaultdict(dict); V=[]
for l in open(B+'/results/r46_smoke/anc2.jsonl'):
    r=json.loads(l)
    if r.get('kind')=='video': V.append(r); continue
    R[r['id']][r['reading']]=r
for v in V: print({k:v[k] for k in ('video','chunks','sec_per_chunk','final_W','final_n_anchor','final_n_anchor_tok','final_n_vis_store','final_total','nontext_per_chunk','mem_GB')})
cnt=collections.Counter(k for d in R.values() for k in d); print(dict(cnt))
def mx(a,b): return max(abs(x-y) for x,y in zip(a['logits'],b['logits']))
for nm in ('b','c','a_stream','d_self','d'):
    ds=[mx(d['a'],d[nm]) for d in R.values() if nm in d and 'logits' in d[nm]]
    sp=sum(d['a']['pred']==d[nm]['pred'] for d in R.values() if nm in d and 'logits' in d[nm])
    print('a vs',nm,'n',len(ds),'max|dlogit|',round(max(ds),4),'median',round(sorted(ds)[len(ds)//2],4),'same pred',sp)
x=next(iter(R.values()))['a']; print({k:x[k] for k in ('n_prefix','n_recent','n_pending','n_vis_store','n_anchor','n_anchor_tok','W','n_total','n_read')})
print('stash checks', [d['d'].get('stash_check_maxdiff') for d in R.values() if 'd' in d and d['a']['video']=='FaV0tIaWWEg'])
print('d donors', collections.Counter((d['a']['video'], d['d'].get('donor')) for d in R.values() if 'd' in d))
for d in R.values():
    if d['a'].get('att'): print(d['a']['id'], 'a', {k:d['a']['att'].get(k) for k in ('sec','sec2','ntok','n_near','n_vis_near','cache','near','vis_near','fail')}, 'b', {k:d['b']['att'].get(k) for k in ('n_near','near','vis_near')})
print('c shift', [d['c'].get('mean_abs_shift_s') for d in R.values() if 'c' in d][:5])
print('margins a', [d['a']['margin'] for d in R.values()][:8])

