import json, glob, sys, numpy as np, collections, csv
from scipy.stats import spearmanr
L = 'ABCDE'; rng = np.random.default_rng(0); D = sys.argv[1] if len(sys.argv) > 1 else 'evrep'
items = []
for f in sorted(glob.glob(f'results/{D}/*.jsonl')):
    for l in open(f):
        x = json.loads(l)
        for d, r in x['res'].items(): items.append((x['qid'], d, r, x['answer'], x['info'].get(d, {})))
print('asks', len(items), 'streams', len({i[0] for i in items}))
def sm(lp): p = np.exp(np.array(lp)); return p / p.sum()
def kl(p, q): return float((p * (np.log(p + 1e-9) - np.log(q + 1e-9))).sum())
conds = []
for _, _, r, _, _ in items:
    for c in r:
        if c not in conds: conds.append(c)
def vals(c):
    out = []
    for qid, d, r, a, _ in items:
        if c in r and 'full' in r:
            v = r[c]; out.append(dict(qid=qid, acc=float(int(np.argmax(v['lp'])) == L.index(a)), kl=kl(sm(r['full']['lp']), sm(v['lp'])), err=v['err'], mass=v['mass'], stored=v['stored'], att=v['attended']))
    return out
def boot(a, b, key='acc'):
    by = collections.defaultdict(list)
    for qid, d, r, an, _ in items:
        if a in r and b in r:
            fa = float(int(np.argmax(r[a]['lp'])) == L.index(an)) if key == 'acc' else kl(sm(r['full']['lp']), sm(r[a]['lp']))
            fb = float(int(np.argmax(r[b]['lp'])) == L.index(an)) if key == 'acc' else kl(sm(r['full']['lp']), sm(r[b]['lp']))
            by[qid].append(fa - fb)
    ks = list(by); tot = np.array([sum(by[k]) for k in ks]); cnt = np.array([len(by[k]) for k in ks]); bs = []
    for _ in range(2000): i = rng.integers(0, len(ks), len(ks)); bs.append(tot[i].sum() / cnt[i].sum())
    return f'{tot.sum() / cnt.sum():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
rows = []
print(f"{'condition':100s} {'acc':>6s} {'KL':>6s} {'err':>6s} {'mass':>6s} {'stored':>7s} {'attended':>8s}")
for c in conds:
    v = vals(c); m = lambda k: float(np.mean([t[k] for t in v]))
    print(f"{c:100s} {m('acc'):6.3f} {m('kl'):6.3f} {m('err'):6.3f} {m('mass'):6.3f} {m('stored'):7.0f} {m('att'):8.0f}")
    rows.append(dict(condition=c, n=len(v), accuracy=round(m('acc'), 4), kl_to_full=round(m('kl'), 4), readout_error=round(m('err'), 4), attention_share_on_details=round(m('mass'), 4), stored_tokens=round(m('stored')), attended_tokens=round(m('att'))))
print('== paired differences (accuracy; KL to full)')
pairs = [('full', 'window only')]
for t in [0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5]: pairs.append((f'all evicted as representatives, similarity {t}', 'full'))
pairs += [('all evicted as representatives, similarity 0.8, each counted once', 'all evicted as representatives, similarity 0.8'),
          ('all evicted as representatives, similarity 0.8, most recent member as representative', 'all evicted as representatives, similarity 0.8')]
for B in [128, 256, 512, 1024]:
    base = f'{B}: exact most-used'
    for c in [f'{B}: equal share per segment, counted', f'{B}: most-used groups, similarity 0.9, counted', f'{B}: most-used groups, similarity 0.8, counted',
              f'{B}: most-used groups, similarity 0.7, counted', f'{B}: most-used groups, similarity 0.8, counted once']: pairs.append((c, base))
    pairs.append((base, 'full'))
pairs += [('512: most-used groups, similarity 0.8, counted, grouped within chunk', '512: most-used groups, similarity 0.8, counted'),
          ('512: most-used groups, similarity 0.8, counted, grouped within whole stream', '512: most-used groups, similarity 0.8, counted')]
for a, b in pairs:
    if a in conds and b in conds:
        da, dk = boot(a, b, 'acc'), boot(a, b, 'kl'); print(f'   {a}  minus  {b}: acc {da} | KL {dk}'); rows.append(dict(condition=f'{a} minus {b}', accuracy=da, kl_to_full=dk))
print('== does single-layer readout error predict answer change? (Spearman over conditions, per ask, then mean; and pooled)')
per, E, K = [], [], []
for qid, d, r, a, _ in items:
    cs = [c for c in r if c not in ('full',)]; e = [r[c]['err'] for c in cs]; k_ = [kl(sm(r['full']['lp']), sm(r[c]['lp'])) for c in cs]
    if len(cs) > 3: per.append(spearmanr(e, k_)[0]); E += e; K += k_
print('   mean per-ask Spearman(err, KL) %.3f; pooled %.3f' % (np.nanmean(per), spearmanr(E, K)[0]))
per2 = []
for qid, d, r, a, _ in items:
    cs = [c for c in r if c not in ('full',)]; ms = [abs(r[c]['mass'] - r['full']['mass']) for c in cs]; k_ = [kl(sm(r['full']['lp']), sm(r[c]['lp'])) for c in cs]
    if len(cs) > 3: per2.append(spearmanr(ms, k_)[0])
print('   mean per-ask Spearman(|attention share - full share|, KL) %.3f' % np.nanmean(per2))
I = [i[4] for i in items]; print('   evicted tokens mean %.0f; segments mean %.1f; groups per threshold:' % (np.mean([i['N'] for i in I]), np.mean([i['segments'] for i in I])), {t: round(float(np.mean([i['groups'][t] for i in I]))) for t in I[0]['groups']})
with open(f'results/{D}_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for r_ in rows for k in r_}, key=lambda k: ['condition', 'n', 'accuracy', 'kl_to_full', 'readout_error', 'attention_share_on_details', 'stored_tokens', 'attended_tokens'].index(k))); w.writeheader(); w.writerows(rows)
