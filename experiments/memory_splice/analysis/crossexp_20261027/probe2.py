#!/usr/bin/env python3
"""Read-only: describe specific LVBench cache files (structure + per-video question keys) for the representation inventory."""
import json, glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'probe_caches.py')).read().split('res = []')[0])
R = E + '/memory_splice/results/'
targets = [R + 'lab/lvb_p0.pt', R + 'lab2/lvb_p0.pt', sorted(glob.glob(R + 'lvb_forkcap/*_mem.pt'), key=os.path.getsize)[0], R + 'loc/feat.pt',
           sorted(glob.glob(R + 'kvres/*.pt'), key=os.path.getsize)[0], sorted(glob.glob(R + 'cdata/*.pt'), key=os.path.getsize)[0]]
out = []
for p in targets:
    try:
        o = load(p); d = {'file': p.replace(E, ''), 'size_MB': os.path.getsize(p) / 1e6, 'structure': desc(o, maxd=5)}
        if p.endswith('lvb_p0.pt') and isinstance(o, list): d['n_items'] = len(o); d['first_keys'] = list(o[0].keys()) if isinstance(o[0], dict) else None
        out.append(d)
    except Exception as e: out.append({'file': p, 'error': repr(e)[:300]})
    print(p, flush=True)
# lvb_route3 and lvb_capevid / lvb_textstream question-row fields (non-res keys with example values)
for d in ['lvb_route3', 'lvb_textstream', 'lvb_capevid', 'lvb_boost', 'lvb_forkread', 'lvb_unified', 'lvb_evonly', 'lvb_capcheck']:
    f = sorted(glob.glob(R + d + '/p*.jsonl') + glob.glob(R + d + '/fold*.jsonl'))[0]
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') in (None, 'q') and 'res' in r:
            out.append({'file': f.replace(E, ''), 'row_fields': {k: (desc(v, maxd=3) if k not in ('res',) else sorted(r['res'])[:3]) for k, v in r.items()}}); break
json.dump(out, open(E + '/memory_splice/analysis/crossexp_20261027/cache_probe2.json', 'w'), indent=1, default=str)
print('done')
