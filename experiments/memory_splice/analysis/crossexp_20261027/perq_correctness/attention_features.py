#!/usr/bin/env python3
"""Per-question attention and store facts from small result files (read-only): rep_flip (answer-position attention shares,
mean over full-attention layers 3..31), lvb_boost res_mass for the unboosted conditions, lvb_route3 diag, lvb_capevid caption-store facts.
Later file wins for duplicate uids (evalkit rule); smoke/dummy files skipped."""
import json, glob, re, numpy as np, pandas as pd
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/results/'
OUT = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice/analysis/crossexp_20261027/perq_correctness/'
SIDE = re.compile(r'smoke|dummy|debug|_train\.jsonl|screen', re.I)
def rows(dn):
    out = {}
    for f in sorted(glob.glob(E + dn + '/*.jsonl')):
        if SIDE.search(f.split('/')[-1]): continue
        for l in open(f):
            try: r = json.loads(l)
            except Exception: continue
            if r.get('kind') in (None, 'q') and 'uid' in r: out[str(r['uid'])] = r
    return out
D = {}
for u, r in rows('rep_flip').items():
    d = D.setdefault(u, {})
    for cn, tag in [('grp', 'grp'), ('tok', 'tok'), ('grp + caption KV', 'grpcap'), ('grp + retrieved notes', 'grpnotes')]:
        x = r['res'].get(cn)
        if not isinstance(x, dict) or 'attn' not in x: continue
        L = list(x['attn'].values())
        for part in ['store', 'store evidence', 'window', 'question', 'caption', 'caption evidence', 'notes', 'notes evidence']:
            if part in L[0]: d[f'att_{tag}_{part.replace(" ", "_")}'] = float(np.mean([l[part] for l in L]))
            if part == 'store evidence' and part in L[0]:
                d[f'att_{tag}_store_evidence_deep'] = float(np.mean([l[part] for k, l in x['attn'].items() if int(k) >= 19]))
        for kk in ['n_store', 'n_store_evidence', 'n_caption', 'n_caption_evidence', 'n_notes_evidence_lines']:
            if kk in x: d[f'{tag}_{kk}'] = x[kk]
for u, r in rows('lvb_boost').items():
    d = D.setdefault(u, {}); rm = r.get('res_mass', {})
    for cn, tag in [('grp alpha 1', 'grp'), ('tok alpha 1', 'tok')]:
        if cn in rm: d[f'boostmass_{tag}_evidence'] = rm[cn]['evidence']; d[f'boostmass_{tag}_random'] = rm[cn]['random']
    for kk in ['grp_n_store', 'grp_n_evidence', 'grp_n_random', 'tok_n_store', 'tok_n_evidence', 'tok_n_random']:
        if kk in r: d['boost_' + kk] = r[kk]
for u, r in rows('lvb_route3').items():
    d = D.setdefault(u, {})
    for kk, v in (r.get('diag') or {}).items(): d['route3_' + re.sub(r'[^a-z0-9]+', '_', kk.lower()).strip('_')] = v
for u, r in rows('lvb_capevid').items():
    d = D.setdefault(u, {})
    for kk, v in r.items():
        if kk in ('uid', 'video', 'answer', 'a', 'b', 'qtype', 'duration', 'kind', 'res'): continue
        if isinstance(v, (int, float, bool)): d['capevid_' + kk] = float(v)
df = pd.DataFrame.from_dict(D, orient='index'); df.index.name = 'uid'
df.to_csv(OUT + 'attention_features.csv')
print(df.shape); print(df.notna().sum().to_string())
