import json, glob, os, numpy as np
S = os.environ['S']; R = [json.loads(l) for f in glob.glob(f'{S}/results/base/part*.jsonl') for l in open(f)]
R = list({r['qid']: r for r in R}.values()); print('samples', len(R))
L = 'ABCDE'; ok = lambda lp, a: int(int(np.argmax(lp)) == L.index(a))
txt = np.array([ok(r['res']['text_only'], r['answer']) for r in R]); ev = np.array([ok(r['res']['evidence_only'], r['answer']) for r in R])
print('text-only acc %.3f, evidence-only acc %.3f (chance 0.20)' % (txt.mean(), ev.mean()))
keep = (txt == 0) & (ev == 1); print('kept (text wrong & evidence right):', keep.sum())
rng = np.random.default_rng(0)
def ci(x):
    x = np.asarray(x, float); b = rng.choice(x, (5000, len(x))).mean(1); return '%.3f [%.2f,%.2f]' % (x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))
dists = ['0', '30', '60', '120', '240', '480']; wins = sorted({k.split('_')[0] for r in R for d in dists if d in r['res'] for k in r['res'][d] if k.startswith('win')}, key=lambda w: int(w[3:]))
for subset, sel in [('all', np.ones(len(R), bool)), ('kept', keep)]:
    print('=====', subset)
    for d in dists:
        rows = [r for r, s in zip(R, sel) if s and d in r['res']]
        if not rows: continue
        line = f'd={d:>3}s n={len(rows)} full {np.mean([ok(r["res"][d]["full"], r["answer"]) for r in rows]):.3f}'
        for w in wins:
            car = [ok(r['res'][d][w + '_carry'], r['answer']) for r in rows]; res = [ok(r['res'][d][w + '_reset'], r['answer']) for r in rows]
            evin = np.mean([r['res'][d][w + '_ev_in'] for r in rows])
            line += f' | {w} (evidence in window {evin:.2f}) carry {np.mean(car):.3f} reset {np.mean(res):.3f} carry-reset {ci(np.array(car) - np.array(res))}'
        print(line)
    # pooled over points where evidence is out of window
    for w in wins:
        car, res, fu = [], [], []
        for r, s in zip(R, sel):
            if not s: continue
            for d in dists:
                if d in r['res'] and r['res'][d][w + '_ev_in'] == 0:
                    car.append(ok(r['res'][d][w + '_carry'], r['answer'])); res.append(ok(r['res'][d][w + '_reset'], r['answer'])); fu.append(ok(r['res'][d]['full'], r['answer']))
        if car: print(f'{w} evidence OUT of window, pooled n={len(car)}: full {np.mean(fu):.3f} carry {np.mean(car):.3f} reset {np.mean(res):.3f} carry-reset {ci(np.array(car)-np.array(res))} full-carry {ci(np.array(fu)-np.array(car))}')

