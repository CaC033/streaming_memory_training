#!/usr/bin/env python3
"""Read-only structure probe of representation caches: for each directory list files and sizes, then load the
smallest and one median-size tensor file (torch/numpy) and describe keys, shapes and dtypes (depth <= 4)."""
import os, sys, json, glob, re, collections
import numpy as np
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
OUT = E + '/memory_splice/analysis/crossexp_20261027/cache_probe.json'
MS = E + '/memory_splice/results/'
DIRS = [MS + d for d in ['ucache', 'rcache', 'cdata', 'lab', 'lab2', 'lab2_dummy', 'lab3', 'lab3_fold0', 'lab3_fold1', 'lab_debug', 'lab_summary',
        'lab2_summary', 'kvres', 'mcost', 'mcost2', 'loc', 'lvb_forkcap', 'lvb_forkcap_smoke', 'lvb_forkcap_smoke2', 'lvb_cap', 'lvb_selfqa',
        'rep_flip', 'rep_textstream', 'rep_store', 'rep_coarse', 'rep_ttt', 'segfeat', 'segemb', 'segemb_bf', 'bf_err', 'bf_err2', 'bf_tok',
        'bf_sum', 'spec_drift', 'gm_err', 'beacon', 'beacon2', 'beacon2_smoke', 'lvb_card2_pilot', 'lvb_card2_pilot/lora', 'lvb_card2_smoke2',
        'lvb_card2_smoke3', 'evrep', 'tstate_smoke']] + \
       [E + '/lvu_oracle_ecbench/results/' + d for d in ['oracle_9b_full/scores', 'nonoracle_9b_full/scores', 'oracle_q35/scores', 'bf_write']] + \
       [E + '/lvu_oracle_ecbench/data/frames1fps', E + '/lvu_oracle_ecbench/data/videos_raw', E + '/lvu_oracle_ecbench/data/videos_1fps',
        E + '/malow_control/data/lvb_frame_cache', E + '/malow_control/data/lvb_videos', E + '/malow_control/data/ovo_chunked_2fps',
        E + '/memory_splice/runs', E + '/memory_splice/textmem/cap', E + '/memory_splice/textmem/ops', E + '/memory_splice/data/nextqa']
SINGLE = [MS + f for f in ['bf_feat.pt', 'spec_profiles.pt', 'cbuilder_fold0.pt', 'cbuilder2_fold0.pt', 'cbuilder_untrained.pt', 'lvb_boost3/anticip_scores.json']]
def desc(o, d=0, maxd=4, maxk=14):
    import torch
    if isinstance(o, torch.Tensor): return f'tensor{tuple(o.shape)} {str(o.dtype).replace("torch.", "")}'
    if isinstance(o, np.ndarray): return f'array{o.shape} {o.dtype}'
    if isinstance(o, dict):
        if d >= maxd: return f'dict[{len(o)}]'
        ks = list(o.keys())
        out = {str(k): desc(o[k], d + 1, maxd, maxk) for k in ks[:maxk]}
        if len(ks) > maxk: out['...'] = f'{len(ks)} keys total; e.g. ' + ', '.join(map(str, ks[maxk:maxk + 5]))
        return out
    if isinstance(o, (list, tuple)):
        if not o: return f'{type(o).__name__}[0]'
        if d >= maxd: return f'{type(o).__name__}[{len(o)}]'
        return {f'{type(o).__name__}[{len(o)}] first': desc(o[0], d + 1, maxd, maxk)}
    if isinstance(o, (int, float, str, bool)) or o is None: return repr(o)[:60]
    return type(o).__name__
def load(p):
    import torch
    if p.endswith('.pt') or p.endswith('.pth') or p.endswith('.bin'): return torch.load(p, map_location='cpu', weights_only=False)
    if p.endswith('.npz'): z = np.load(p, allow_pickle=True); return {k: z[k] for k in z.files}
    if p.endswith('.npy'): return np.load(p, allow_pickle=True)
    if p.endswith('.json'): return json.load(open(p))
    if p.endswith('.jsonl'): return json.loads(open(p).readline())
    if p.endswith('.safetensors'):
        from safetensors.torch import load_file; return load_file(p)
    return None
res = []
for d in DIRS:
    r = {'path': d, 'exists': os.path.isdir(d)}
    if not r['exists']: res.append(r); continue
    files = []
    for dp, dn, fn in os.walk(d):
        for f in fn:
            p = os.path.join(dp, f)
            try: files.append((p, os.path.getsize(p)))
            except Exception: pass
    r['n_files'] = len(files); r['size_GB'] = sum(s for _, s in files) / 1e9
    r['ext'] = dict(collections.Counter(os.path.splitext(p)[1] for p, _ in files))
    r['name_patterns'] = dict(collections.Counter(re.sub(r'\d+', 'N', os.path.basename(p)) for p, _ in files).most_common(8))
    r['sample_names'] = sorted(os.path.basename(p) for p, _ in files)[:6]
    tens = sorted([(p, s) for p, s in files if p.endswith(('.pt', '.npz', '.npy', '.json', '.jsonl', '.safetensors', '.pth'))], key=lambda x: x[1])
    probes = []
    if tens:
        pick = [tens[0]] + ([tens[len(tens) // 2]] if len(tens) > 2 else [])
        for p, s in pick:
            if s > 3e9: probes.append({'file': os.path.basename(p), 'size_MB': s / 1e6, 'structure': 'skipped (>3 GB)'}); continue
            try: probes.append({'file': os.path.relpath(p, d), 'size_MB': s / 1e6, 'structure': desc(load(p))})
            except Exception as e: probes.append({'file': os.path.relpath(p, d), 'error': repr(e)[:200]})
    r['probes'] = probes
    res.append(r); print(d, r['n_files'], round(r['size_GB'], 2), flush=True)
for p in SINGLE:
    r = {'path': p, 'exists': os.path.exists(p)}
    if r['exists']:
        r['size_GB'] = os.path.getsize(p) / 1e9
        try: r['probes'] = [{'file': os.path.basename(p), 'structure': desc(load(p))}]
        except Exception as e: r['probes'] = [{'error': repr(e)[:200]}]
    res.append(r)
json.dump(res, open(OUT, 'w'), indent=1, default=str)
print('done', len(res))
