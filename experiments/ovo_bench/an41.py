"""ovo-41/42 analysis: python an41.py results/r41 [pattern] -> an41_*.csv/json + printed summary (pre-registered selection and kill rules)."""
import sys, json, glob, hashlib, csv, numpy as np
D = sys.argv[1]; PAT = sys.argv[2] if len(sys.argv) > 2 else 'run_p*.jsonl'
SEG = ['seg 1s K8', 'seg 1s K32', 'seg 10s K8']; GATE = ['gate p99 b1', 'gate p99.9 b1', 'gate p99 b2']
rows = {}
for f in sorted(glob.glob(f'{D}/{PAT}')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        rows.setdefault(r['id'], r)
rows = list(rows.values())
half = lambda v: 'A' if int(hashlib.md5(v.encode()).hexdigest(), 16) % 2 == 0 else 'B'
ok = lambda d, gt: int(np.argmax(d['lg']) == gt)
mg = lambda lg, gt: float(np.asarray(lg)[gt] - np.max(np.delete(np.asarray(lg), gt)))
for r in rows:
    r['half'] = half(r['video']); r['right'] = int(r['grp'] == 'right' and ok(r['native']['unchanged'], r['gt']))
print('questions', len(rows), 'videos', len({r['video'] for r in rows}), 'difficulty 1', sum(r['D1'] for r in rows), 'controls', sum(r['role'] == 'control' for r in rows),
      'half A videos', len({r['video'] for r in rows if r['half'] == 'A'}))
def boot(vals, vids, B=2000):
    if len(vals) == 0: return (np.nan, np.nan, np.nan)
    vals = np.asarray(vals, float); vids = np.asarray(vids); u = np.unique(vids); ix = {v: np.where(vids == v)[0] for v in u}; rg = np.random.default_rng(0)
    o = [vals[np.concatenate([ix[v] for v in rg.choice(u, len(u))])].mean() for _ in range(B)]
    return float(vals.mean()), float(np.percentile(o, 2.5)), float(np.percentile(o, 97.5))
F3 = lambda t: '%+.3f [%+.3f, %+.3f]' % t
def four(G, a, b):
    x = [(ok(r['native'][a], r['gt']), ok(r['native'][b], r['gt'])) for r in G]
    return 'both %d / only unchanged %d / only new read %d / neither %d' % (sum(p and q for p, q in x), sum(p and not q for p, q in x), sum(q and not p for p, q in x), sum(not p and not q for p, q in x))
# sanity
pm = [r for r in rows if 'plain manual' in r['native']]
if pm: print('sanity: manual softmax read vs flash read, max |logit diff| %.3f over %d questions, same prediction %d/%d' % (
    max(max(abs(a - b) for a, b in zip(r['native']['plain manual']['lg'], r['native']['unchanged']['lg'])) for r in pm), len(pm),
    sum(ok(r['native']['plain manual'], r['gt']) == ok(r['native']['unchanged'], r['gt']) for r in pm), len(pm)))
print('base full KV vs ovo-38/40 rows: same prediction %d/%d' % (sum(int(np.argmax(r['native']['unchanged']['lg']) == np.argmax(r['lgF38'])) for r in rows), len(rows)))
# ---- selection on half-A right questions only
TAB = []; chosen = {}
for fam, names in (('段长归一稀疏读取', SEG), ('阈值旁路', GATE)):
    GA = [r for r in rows if r['half'] == 'A' and r['right']]; cand = []
    for n in names:
        sh = np.median([r['native'][n]['share'] for r in GA]); dacc = np.mean([ok(r['native'][n], r['gt']) - ok(r['native']['unchanged'], r['gt']) for r in GA])
        dist = 0 if 0.10 <= sh <= 0.20 else min(abs(sh - 0.10), abs(sh - 0.20)); cand.append((dist, -dacc, n, sh, dacc))
        print(f'selection [{fam}] {n:14s} half-A right n={len(GA)}: median evidence share {sh:.3f}, accuracy change {dacc:+.3f}')
    c = sorted(cand)[0]; chosen[fam] = c[2]; print(f'  -> chosen {c[2]}')
base_sh = {g: np.median([r['native']['plain manual']['share'] for r in rows if (r['D1'] if g == 'D1' else r['right']) and 'plain manual' in r['native']]) for g in ('D1', 'right')}
# ---- evaluation of every setting (chosen ones are the pre-registered tests)
def push(d, r): return mg(d['lens23'], r['gt']) - mg(r['lensQ23'], r['gt'])
groups = {'难题一（全部）': lambda r: r['D1'], '难题一（B 半）': lambda r: r['D1'] and r['half'] == 'B', '答对组（B 半）': lambda r: r['right'] and r['half'] == 'B',
          '全部题（B 半）': lambda r: r['half'] == 'B', '答对组（全部）': lambda r: r['right'], '全部题（全部）': lambda r: True}
for n in SEG + GATE:
    for gname, flt in groups.items():
        G = [r for r in rows if flt(r) and n in r['native']]
        if not G: continue
        v = [r['video'] for r in G]
        da = boot([ok(r['native'][n], r['gt']) - ok(r['native']['unchanged'], r['gt']) for r in G], v)
        dm = boot([mg(r['native'][n]['lg'], r['gt']) - mg(r['native']['unchanged']['lg'], r['gt']) for r in G], v)
        sh = [r['native'][n]['share'] for r in G]; dp = boot([push(r['native'][n], r) - push(r['native']['unchanged'], r) for r in G], v)
        TAB.append(dict(setting=n, chosen=int(n in chosen.values()), group=gname, n=len(G), acc_unchanged=np.mean([ok(r['native']['unchanged'], r['gt']) for r in G]),
                        d_acc=da[0], d_acc_lo=da[1], d_acc_hi=da[2], d_margin=dm[0], d_margin_lo=dm[1], d_margin_hi=dm[2], share_median=float(np.median(sh)),
                        share_in_band=float(np.mean([(0.10 <= s <= 0.20) for s in sh])), share_over_20=float(np.mean([s > 0.20 for s in sh])), d_push23=dp[0], d_push23_lo=dp[1], d_push23_hi=dp[2]))
print('\nmedian evidence share, unchanged read: difficulty 1 %.3f, right %.3f' % (base_sh['D1'], base_sh['right']))
for t in TAB:
    if t['group'] in ('难题一（全部）', '答对组（B 半）', '全部题（B 半）', '答对组（全部）'):
        print('%s%-14s %-10s n=%3d acc unchanged %.3f  change %s  margin %s  share median %.3f in 10-20%% %.2f >20%% %.2f  push23 %s' % ('*' if t['chosen'] else ' ', t['setting'], t['group'], t['n'], t['acc_unchanged'],
              F3((t['d_acc'], t['d_acc_lo'], t['d_acc_hi'])), F3((t['d_margin'], t['d_margin_lo'], t['d_margin_hi'])), t['share_median'], t['share_in_band'], t['share_over_20'], F3((t['d_push23'], t['d_push23_lo'], t['d_push23_hi']))))
# ---- content control and kill rules for the chosen settings
print()
CC = {}
for fam, n in chosen.items():
    G = [r for r in rows if r['D1'] and f'spliced own {n}' in r['native']]; v = [r['video'] for r in G]
    g_own = [ok(r['native'][f'spliced own {n}'], r['gt']) - ok(r['native']['spliced own unchanged'], r['gt']) for r in G]
    g_oth = [ok(r['native'][f'spliced other {n}'], r['gt']) - ok(r['native']['spliced other unchanged'], r['gt']) for r in G]
    cc = boot(np.array(g_own) - np.array(g_oth), v); bo = boot(g_own, v); bt = boot(g_oth, v)
    NAN = dict(n=0, d_acc=np.nan, d_acc_lo=np.nan, d_acc_hi=np.nan)
    gt_ = lambda g: next((t for t in TAB if t['setting'] == n and t['group'] == g), NAN)
    d1, rb, ab = gt_('难题一（全部）'), gt_('答对组（B 半）'), gt_('全部题（B 半）')
    kill = []
    if d1['d_acc_lo'] <= 0: kill.append('难题一增益下界 <= 0')
    if cc[1] <= 0: kill.append('不高于别的视频对照')
    if rb['d_acc'] < -0.01: kill.append('B 半答对组损失 > 1 分')
    if ab['d_acc'] < -0.01: kill.append('B 半全部题损失 > 1 分')
    CC[fam] = dict(setting=n, n=len(G), gain_own=bo, gain_other=bt, own_minus_other=cc, kill=kill)
    print(f'[{fam}] chosen {n}: difficulty-1 gain {F3((d1["d_acc"], d1["d_acc_lo"], d1["d_acc_hi"]))} (n={d1["n"]}); {four([r for r in rows if r["D1"]], "unchanged", n)}')
    print(f'   content control (n={len(G)}): gain with own evidence KV {F3(bo)}, with other-video KV {F3(bt)}, own - other {F3(cc)}')
    print(f'   right half B {rb["d_acc"]:+.3f} (n={rb["n"]}), all half B {ab["d_acc"]:+.3f} (n={ab["n"]}); right four-cell (all) {four([r for r in rows if r["right"]], "unchanged", n)}')
    print('   VERDICT:', 'killed: ' + '; '.join(kill) if kill else 'passes all pre-registered rules')
# ---- ovo-42
print()
G = [r for r in rows if r['D1'] and 'reread' in r]; C_ = [r for r in rows if r.get('role') == 'control' and 'reread' in r]
RE = {}
for gname, GG in (('难题一', G), ('答对对照', C_)):
    v = [r['video'] for r in GG]
    for tag in ('evidence', 'random span', 'other video'):
        H = [r for r in GG if tag in r['reread']]
        acc = boot([ok(r['reread'][tag], r['gt']) for r in H], [r['video'] for r in H])
        dm = boot([mg(r['reread'][tag]['lg'], r['gt']) - mg(r['native']['unchanged']['lg'], r['gt']) for r in H], [r['video'] for r in H])
        rec = np.mean([mg(r['reread'][tag]['lg'], r['gt']) - mg(r['native']['unchanged']['lg'], r['gt']) for r in H]) / np.mean([mg(r['lgC38'], r['gt']) - mg(r['native']['unchanged']['lg'], r['gt']) for r in H]) if gname == '难题一' else float('nan')
        RE[(gname, tag)] = dict(n=len(H), acc=acc, d_margin=dm, recovery=rec, push23=float(np.mean([mg(r['reread'][tag]['lens23'], r['gt']) - mg(r['lensQ23'], r['gt']) for r in H])))
        print(f're-read [{gname}] {tag:12s} n={len(H):3d} accuracy {acc[0]:.3f} [{acc[1]:.3f}, {acc[2]:.3f}] (unchanged {np.mean([ok(r["native"]["unchanged"], r["gt"]) for r in H]):.3f}); margin change {F3(dm)}; margin recovery vs clip {rec:.2f}; push23 {RE[(gname, tag)]["push23"]:.2f}')
    for a, b in (('evidence', 'random span'), ('evidence', 'other video')):
        H = [r for r in GG if a in r['reread'] and b in r['reread']]
        d = boot([ok(r['reread'][a], r['gt']) - ok(r['reread'][b], r['gt']) for r in H], [r['video'] for r in H]); RE[(gname, a + ' minus ' + b)] = d
        print(f'   [{gname}] {a} minus {b}: {F3(d)} (n={len(H)})')
H = [r for r in G if 'evidence' in r['reread']]
fixed = np.mean([ok(r['reread']['evidence'], r['gt']) for r in H]); ki = []
if fixed < 0.30: ki.append('修好 < 30%')
if RE[('难题一', 'evidence minus random span')][1] <= 0: ki.append('不高于随机一段')
sec = [r['reread']['evidence']['sec'] for r in G + C_]; tok = [r['reread']['evidence']['tokens'] for r in G + C_]; vt = [r['reread']['evidence']['visual_tokens'] for r in G + C_]
print(f'ovo-42 VERDICT: difficulty-1 fixed {fixed:.3f} -> ' + ('killed: ' + '; '.join(ki) if ki else 'passes'))
print(f'latency (re-feed + answer) median {np.median(sec):.2f} s, 90th pct {np.percentile(sec, 90):.2f} s; re-fed tokens median {np.median(tok):.0f} (visual {np.median(vt):.0f}); evidence seconds median {np.median([r["evk"][1] - r["evk"][0] + 1 for r in G + C_]):.0f}')
EA = [r for r in rows if 'reread' in r and 'evidence alone' in r['reread']]
if EA: print('sanity: evidence alone via re-read path vs ovo-38 clip answer: same prediction %d/%d, max |logit diff| %.3f, accuracy %.3f (ovo-38 clip %.3f)' % (
    sum(int(np.argmax(r['reread']['evidence alone']['lg']) == np.argmax(r['lgC38'])) for r in EA), len(EA),
    max(max(abs(a - b) for a, b in zip(r['reread']['evidence alone']['lg'], r['lgC38'])) for r in EA),
    np.mean([ok(r['reread']['evidence alone'], r['gt']) for r in EA]), np.mean([int(np.argmax(r['lgC38']) == r['gt']) for r in EA])))
# declared addition: strict evidence chunks (no +-5 s margin) read alone = ceiling for re-reading the same chunks
GE = [r for r in rows if r['D1'] and 'reread' in r and 'evidence alone' in r['reread']]
if GE:
    al = [ok(r['reread']['evidence alone'], r['gt']) for r in GE]; ins = [ok(r['reread']['evidence'], r['gt']) for r in GE]
    print('difficulty 1: evidence alone (no margin) accuracy %.3f (n=%d); four-cell alone vs re-read in full cache: both %d / only alone %d / only re-read %d / neither %d' % (
        np.mean(al), len(GE), sum(p and q for p, q in zip(al, ins)), sum(p and not q for p, q in zip(al, ins)), sum(q and not p for p, q in zip(al, ins)), sum(not p and not q for p, q in zip(al, ins))))
    H2 = [r for r, p in zip(GE, al) if p]
    if H2: fx2 = boot([ok(r['reread']['evidence'], r['gt']) for r in H2], [r['video'] for r in H2]); print('   fixed among those the evidence alone answers right: %.3f [%.3f, %.3f] (n=%d)' % (fx2 + (len(H2),)))
    RE[('难题一', 'evidence alone ceiling')] = dict(alone_acc=float(np.mean(al)), n=len(GE), fixed_given_alone_right=fx2 if H2 else None)
skipped = [r for r in rows if (r['D1'] or r.get('role') == 'control') and 'reread' not in r]
print('difficulty 1 / controls without splice or re-read (evidence > 600 s):', sum(r['D1'] for r in skipped), '/', sum(r.get('role') == 'control' for r in skipped))
with open(f'{D}/an41_table.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(TAB[0]), lineterminator='\n'); w.writeheader(); [w.writerow(t) for t in TAB]
json.dump(dict(chosen=chosen, content_control={k: {kk: vv for kk, vv in d.items()} for k, d in CC.items()}, reread={f'{a}|{b}': v for (a, b), v in RE.items()}), open(f'{D}/an41_summary.json', 'w'), default=str, ensure_ascii=False)
with open(f'{D}/an41_perq.csv', 'w', newline='') as f:
    w = csv.writer(f, lineterminator='\n'); names = ['unchanged'] + SEG + GATE
    w.writerow(['id', 'video', 'half', 'grp', 'task', 'difficulty1', 'control', 'right', 'gt'] + [f'correct {n}' for n in names] + [f'margin {n}' for n in names] + [f'share {n}' for n in names] +
               ['correct reread evidence', 'correct reread random', 'correct reread other video', 'correct evidence alone', 'margin reread evidence', 'margin reread random', 'margin reread other video', 'reread seconds', 'reread tokens'] +
               [f'correct spliced {w_} {n}' for n in ['unchanged'] + list(chosen.values()) for w_ in ('own', 'other')])
    for r in rows:
        rr = r.get('reread', {})
        w.writerow([r['id'], r['video'], r['half'], r['grp'], r['task'], r['D1'], int(r.get('role') == 'control'), r['right'], r['gt']] + [ok(r['native'][n], r['gt']) for n in names] +
                   [round(mg(r['native'][n]['lg'], r['gt']), 4) for n in names] + [round(r['native']['plain manual' if n == 'unchanged' else n]['share'], 5) for n in names] +
                   [ok(rr[t], r['gt']) if t in rr else '' for t in ('evidence', 'random span', 'other video', 'evidence alone')] +
                   [round(mg(rr[t]['lg'], r['gt']), 4) if t in rr else '' for t in ('evidence', 'random span', 'other video')] +
                   [rr['evidence']['sec'] if 'evidence' in rr else '', rr['evidence']['tokens'] if 'evidence' in rr else ''] +
                   [ok(r['native'][f'spliced {w_} {n}'], r['gt']) if f'spliced {w_} {n}' in r['native'] else '' for n in ['unchanged'] + list(chosen.values()) for w_ in ('own', 'other')])
print('wrote', D)
