import json, glob, numpy as np
R = [json.loads(l) for f in sorted(glob.glob('results/lvb_ttt2/p*.jsonl')) for l in open(f)]
Q = [r for r in R if r.get('kind') == 'q']; VV = [r for r in R if r.get('kind') == 'video']
VAR = ['online, MLP + attention, letter targets', 'online, MLP only, letter targets', 'online, MLP only, answer-text targets', 'offline 2 epochs, MLP + attention, letter targets']
print('questions', len(Q), 'videos', len({r['video'] for r in Q}))
def ok(rs, c): return np.array(['ABCD'[int(np.argmax(r['res'][c]))] == r['answer'] for r in rs], float)
def ent(rs, c): return np.mean([-(np.exp(np.array(r['res'][c])) * np.array(r['res'][c])).sum() for r in rs])
def ci(rs, d):
    vids = sorted({r['video'] for r in rs}); vi = {v: i for i, v in enumerate(vids)}; V = np.array([vi[r['video']] for r in rs]); rng = np.random.default_rng(0)
    s = np.bincount(V, d, len(vids)); n = np.bincount(V, minlength=len(vids)); bs = [s[b].sum() / n[b].sum() for b in (rng.integers(0, len(vids), len(vids)) for _ in range(2000))]
    return f'{d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
print(f"all {len(Q)} q: window {ok(Q, 'window only').mean():.3f}  store {ok(Q, 'window + store').mean():.3f} (entropy {ent(Q, 'window + store'):.3f})")
for v in VAR:
    a = f'window + store + own LoRA ({v})'; print(f"  own LoRA {v}: store+LoRA {ok(Q, a).mean():.3f}  window+LoRA {ok(Q, f'window + own LoRA ({v})').mean():.3f}  entropy {ent(Q, a):.3f}  store+LoRA - store {ci(Q, ok(Q, a) - ok(Q, 'window + store'))}")
print()
for v in VAR:
    o = f'window + store + other-video LoRA ({v})'; S = [r for r in Q if o in r['res']]; a = f'window + store + own LoRA ({v})'
    print(f"{v}  (n={len(S)} q, {len({r['video'] for r in S})} videos with other-video control)")
    print(f"   store {ok(S, 'window + store').mean():.3f} | own {ok(S, a).mean():.3f} | other {ok(S, o).mean():.3f} | entropy own {ent(S, a):.3f} other {ent(S, o):.3f}")
    print(f"   no damage (other - store, need >= -0.01): {ci(S, ok(S, o) - ok(S, 'window + store'))}")
    print(f"   content   (own - other, need >= +0.03):   {ci(S, ok(S, a) - ok(S, o))}")
    print(f"   own - store: {ci(S, ok(S, a) - ok(S, 'window + store'))}")
tr = {}
for x in VV:
    for k, d in x['train'].items(): tr.setdefault(k, []).append((d['loss_first'], d['loss_last'], d['sec']))
print('\ntraining loss first/last, sec per video:', {k: tuple(np.round(np.mean(v, 0), 3)) for k, v in tr.items()})
