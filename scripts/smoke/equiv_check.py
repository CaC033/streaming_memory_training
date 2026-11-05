"""Bit-for-bit equivalence of the streammem port vs the archived scripts (same node, same job).
usage: python equiv_check.py <outdir>   (expects perhead_old/, perhead_new/, stream_old/, stream_new/)"""
import json, sys, glob, os
O = sys.argv[1]; fails = 0
def qrows(f): return [json.loads(l) for l in open(f) if l.strip() and json.loads(l).get('kind') == 'q']
# per-head: compare R (option scores + attention shares) and coverage for every question and reading
for fo in sorted(glob.glob(f'{O}/perhead_old/v/*.jsonl')):
    fn = fo.replace('perhead_old', 'perhead_new'); a = {r['id']: r for r in qrows(fo)}; b = {r['id']: r for r in qrows(fn)}
    assert a.keys() == b.keys() and a, (len(a), len(b))
    for i in a:
        for key in ('R', 'cov', 'evk', 'gt'):
            if a[i][key] != b[i][key]: fails += 1; print('DIFF perhead', os.path.basename(fo), i, key)
    print('perhead', os.path.basename(fo), 'questions', len(a), 'readings', sorted(next(iter(a.values()))['R']))
# stream eval: compare every q row except timing-free fields are all compared
for fo in sorted(f for f in glob.glob(f'{O}/stream_old/*.jsonl') if os.path.isfile(f)):
    fn = fo.replace('stream_old', 'stream_new'); a = {(r['id'], r['reading']): r for r in qrows(fo)}; b = {(r['id'], r['reading']): r for r in qrows(fn)}
    assert a.keys() == b.keys() and a, (len(a), len(b))
    for k in a:
        ra = dict(a[k]); rb = dict(b[k])
        if ra != rb: fails += 1; print('DIFF stream', os.path.basename(fo), k, {x: (ra.get(x), rb.get(x)) for x in set(ra) | set(rb) if ra.get(x) != rb.get(x)})
    print('stream', os.path.basename(fo), 'rows', len(a), 'readings', sorted({k[1] for k in a}))
print('EQUIV', 'PASS' if fails == 0 else f'FAIL {fails}')
