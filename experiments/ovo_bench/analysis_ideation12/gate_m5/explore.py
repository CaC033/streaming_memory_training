
import json,glob,collections,os
os.chdir('/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench')
er=json.load(open('analysis_ideation12/err_rows.json'))
print(collections.Counter(tuple(sorted(r.keys())) for r in er).most_common(2))
def bucket(r):
    if r['A']==1: return 'A_right'
    if r['stable']==0: return 'noise'
    if r['F']==1: return 'lost'
    if r.get('EV') is None: return 'unk'
    return 'D1' if r['EV']==1 else 'D2'
print(collections.Counter(bucket(r) for r in er))
print('EV vals',collections.Counter(r.get('EV') for r in er), 'F',collections.Counter(r['F'] for r in er))
qs=[json.loads(l) for l in open('data/lvb_full_stream.jsonl')]
qid={q['id']:q for q in qs}; print('stream',len(qs), 'err in stream', sum(r['id'] in qid for r in er))
for pat in ['results/lvb_abl/store_use_nogroup_M8192_p*.jsonl','results/lvb_abl/random_redraw_M8192_p*.jsonl','results/lvb_abl/donor_store_use_nogroup_M8192_p*.jsonl','results/lvb_main/full_use_b0_M8192_p*.jsonl','results/lvb_topup/full_use_b0_M8192_*.jsonl','results/lvb_main/store_use_b0_M8192_p*.jsonl']:
    rs=[json.loads(l) for f in glob.glob(pat) if os.path.isfile(f) for l in open(f)]
    rs=[x for x in rs if x.get('kind')=='q']
    print(pat, len(rs), collections.Counter((x.get('cond'),x.get('reading'),x.get('M'),x.get('score_kind')) for x in rs).most_common(6), 'qfile',collections.Counter(x.get('qfile') for x in rs), 'ids in err', len({x['id'] for x in rs}&{r['id'] for r in er}))
caps=set(os.path.basename(f)[:-5] for f in glob.glob('../memory_splice/results/lvb_cap_hr/*.json'))
vids=collections.Counter(bucket(r) for r in er if r['video'] in caps); print('cap_hr coverage by bucket',vids)
print(glob.glob('**/question_features*.csv',recursive=True)[:5])
ev=[json.loads(l) for f in glob.glob('../memory_splice/results/lvb_evonly/p*.jsonl') for l in open(f)]
print('evonly',len(ev), 'uid in err', len({int(x['uid']) for x in ev}&{r['id'] for r in er}))

