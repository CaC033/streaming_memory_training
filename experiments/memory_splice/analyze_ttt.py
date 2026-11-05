import json, glob, numpy as np, collections, sys
R = [json.loads(l) for f in sorted(glob.glob('results/lvb_ttt/p*.jsonl')) for l in open(f)]
Q = [r for r in R if r.get('kind') == 'q']; T = [r for r in R if r.get('kind') == 'ttt']
L = 'ABCD'
def acc(r, k): return float(int(np.argmax(r['res'][k])) == L.index(r['answer'])) if k in r['res'] else np.nan
keys = list(dict.fromkeys(k for r in Q for k in r['res']))
M = {k: np.array([acc(r, k) for r in Q]) for k in keys}
vid = np.array([r['video'] for r in Q]); uv = sorted(set(vid)); vi = {v: np.where(vid == v)[0] for v in uv}; rng = np.random.default_rng(0)
def ci(d):
    o = []
    for _ in range(2000):
        ii = np.concatenate([vi[v] for v in rng.choice(uv, len(uv))]); x = d[ii]; o.append(np.nanmean(x))
    return np.percentile(o, [2.5, 97.5])
print('questions', len(Q), 'videos', len(uv))
for k in keys: print(f'{np.nanmean(M[k]):.3f}  n={int((~np.isnan(M[k])).sum()):4d}  {k}')
S = 'window + visual store 5%'; SL = 'window + visual store + caption LoRA (online)'; SR = 'window + visual store + retrieved captions'
pairs = [('window + caption LoRA (online)', 'window + caption LoRA (online, other video)', 'own - other LoRA (no store)'),
         (SL, 'window + visual store + caption LoRA (online, other video)', 'own - other LoRA (with store)'),
         ('window + caption LoRA (online)', 'window only', 'LoRA - window only'),
         (SL, S, 'store+LoRA - store'), (SL, SR, 'store+LoRA - store+retrieved captions'),
         ('window + visual store + retrieved captions + caption LoRA (online)', SR, 'store+retrieved+LoRA - store+retrieved'),
         (SR, S, 'store+retrieved - store'), ('window + visual store + caption LoRA (offline 5 epochs)', SL, 'offline - online LoRA (with store)'),
         ('window + visual store + all captions (exceeds window)', S, 'store+all captions - store')]
for a, b, nm in pairs:
    if a in M and b in M:
        d = M[a] - M[b]; lo, hi = ci(d); print(f'{nm}: {np.nanmean(d):+.3f} [{lo:+.3f}, {hi:+.3f}]')
qt = [r['qtype'][0] if isinstance(r['qtype'], list) else r['qtype'] for r in Q]
howmany = np.array(['how many' in r.get('question', '').lower() for r in Q]) if 'question' in Q[0] else None
print('\nby question type (n): store | store+LoRA | store+retrieved | own-other LoRA (with store)')
for t in sorted(set(qt)):
    m = np.array([x == t for x in qt]); f = lambda k: np.nanmean(M[k][m]) if k in M else np.nan
    oo = np.nanmean((M[SL] - M.get('window + visual store + caption LoRA (online, other video)', M[SL] * np.nan))[m])
    print(f'{t:28s} n={m.sum():4d}  {f(S):.3f} | {f(SL):.3f} | {f(SR):.3f} | {oo:+.3f}')
if T: print('\nTTT: loss online first/last %.3f/%.3f, offline last %.3f; train s/chunk %.3f' % tuple(np.mean([t[k] for t in T]) for k in ['loss_online_first', 'loss_online_last', 'loss_offline_last', 'sec_train_online_per_chunk']))
print('tokens: store %.0f, retrieved prompt %.0f, all captions %.0f' % tuple(np.mean([r[k] for r in Q]) for k in ['n_store', 'n_ret_tokens', 'n_all_tokens']))
