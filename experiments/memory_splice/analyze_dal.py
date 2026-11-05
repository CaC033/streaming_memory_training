import json, glob, numpy as np, csv
L = 'ABCDE'; rng = np.random.default_rng(0)
def load(d):
    R = {}
    for f in sorted(glob.glob(d + '/part*.jsonl')):
        for l in open(f): x = json.loads(l); R.setdefault(x['qid'], x)
    return R
def acc(x, c, d): v = x['res'][d].get(c); return None if not isinstance(v, list) else float(int(np.argmax(v)) == L.index(x['answer']))
def ci(per):
    per = np.array(per); bs = [rng.choice(per, len(per)).mean() for _ in range(2000)]; return f'{per.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]'
def paired(R, a, b):
    per = [np.mean(xs) for q in R for xs in [[acc(R[q], a, d) - acc(R[q], b, d) for d in R[q]['res'] if acc(R[q], a, d) is not None and acc(R[q], b, d) is not None]] if xs]
    return ci(per) if per else None
rows = []
for rt in ['cosine', 'time']:
    R = load(f'results/dal_{rt}')
    if not R: continue
    pos = [(q, d) for q in R for d in R[q]['res']]
    print(f"== routing {'semantic (cosine)' if rt == 'cosine' else 'fixed-time'}: questions {len(R)}, positions {len(pos)}")
    for c in ['full KV', 'window only', 'memory']:
        print(f'   {c:62s} {np.mean([acc(R[q], c, d) for q, d in pos]):.3f}')
    for cp in [256, 512]:
        base = f'raw {cp}, per source chunk, equal quota'
        print(f'   {base:62s} {np.mean([acc(R[q], base, d) for q, d in pos]):.3f}')
        for md in ['per source chunk', 'per segment']:
            for wt in ['equal quota', 'by need']:
                nm = f'raw {cp}, {md}, {wt}'; c = 'memory + ' + nm
                v = np.mean([acc(R[q], c, d) for q, d in pos]); ev = np.mean([R[q]['res'][d]['n']['evidence_tokens_kept'][nm] for q, d in pos])
                dlt = paired(R, c, 'memory + ' + f'raw {cp}, per source chunk, equal quota')
                print(f'   {c:62s} {v:.3f} | evidence tokens kept {ev:6.1f} | minus memory + per-chunk equal: {dlt}')
                rows.append(dict(routing=rt, cap=cp, label=md, quota=wt, accuracy=round(float(v), 4), evidence_tokens=round(float(ev), 1), minus_chunk_equal=dlt))
        print(f'   memory + per-chunk equal minus raw only ({cp}): {paired(R, "memory + " + base, base)}')
    ne = [R[q]['res'][d]['n'] for q, d in pos]
    print('   need of evidence chunks %.3f vs other chunks %.3f' % (np.mean([x['need_ev'] for x in ne if x['need_ev'] is not None]), np.mean([x['need_other'] for x in ne if x['need_other'] is not None])))
with open('results/dal_summary.csv', 'w', newline='') as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
