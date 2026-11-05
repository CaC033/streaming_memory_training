import glob, json, re, numpy as np, csv
R = [json.load(open(f)) for f in sorted(glob.glob('results/bf_interleave/*.json'))]
C = ['A_alone', 'A_then_B', 'B_then_A', 'interleaved']; L2I = {L: i for i, L in enumerate('ABCD')}; rng = np.random.default_rng(0)
def num(s):
    m = re.search(r'-?\d+', s or ''); return float(m.group(0)) if m else np.nan
rows = []
def boot(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]; b = rng.choice(x, (10000, len(x))).mean(1); return round(x.mean(), 3), round(np.percentile(b, 2.5), 3), round(np.percentile(b, 97.5), 3)
for kind in ['different_person', 'same_person', 'all']:
    rr = [r for r in R if kind == 'all' or r['kind'] == kind]
    for qk in ['next_step', 'first_step', 'last_step', 'count_steps']:
        M = {}
        for cnd in C:
            if qk == 'count_steps':
                v = np.array([num(r['results'][cnd][qk]) for r in rr]); g = np.array([float(r['questions'][3]['answer']) for r in rr])
                M[cnd] = (v == g).astype(float); M[cnd + '_signed'] = v - g
            else:
                qi = [q['kind'] for q in rr[0]['questions']].index(qk)
                corr, crossB, lpt = [], [], []
                for r in rr:
                    q = r['questions'][qi]; lp = np.array(r['results'][cnd][qk]); pick = int(np.argmax(lp))
                    corr.append(float(pick == L2I[q['answer']])); lpt.append(lp[L2I[q['answer']]])
                    opt = q['options'][pick]; crossB.append(float(opt in r['steps_B'] and opt not in r['steps_A']))
                M[cnd] = np.array(corr); M[cnd + '_crossB'] = np.array(crossB); M[cnd + '_lp'] = np.array(lpt)
        concat = (M['A_then_B'] + M['B_then_A']) / 2
        row = dict(pairs=kind, question=qk, n=len(rr), **{f'acc {c}': round(float(np.nanmean(M[c])), 3) for c in C})
        d = boot(M['interleaved'] - concat); row.update({'interleaved minus concatenated (acc)': d})
        d2 = boot(concat - M['A_alone']); row.update({'concatenated minus A alone (acc)': d2})
        if qk != 'count_steps':
            row.update({f'B-step picked {c}': round(float(M[c + '_crossB'].mean()), 3) for c in C})
            row['interleaved minus concatenated (log-prob)'] = boot(M['interleaved_lp'] - (M['A_then_B_lp'] + M['B_then_A_lp']) / 2)
        else:
            row.update({f'mean signed {c}': round(float(np.nanmean(M[c + '_signed'])), 2) for c in C})
        rows.append(row); print(row)
keys = list(dict.fromkeys(k for r in rows for k in r))
with open('results/bf_interleave_summary.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); [w.writerow({k: r.get(k, '') for k in keys}) for r in rows]
lens = [r['results']['interleaved']['n_frames'] for r in R]; print('combined length s: median', np.median(lens), 'max', max(lens), '| A length median', np.median([r['len_A_s'] for r in R]))
