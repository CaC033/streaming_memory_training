"""ovo-48 analysis (CPU). Text-only readings of the ovo-18 record (results/t48/p*.jsonl + inputs.jsonl). Paired differences,
video bootstrap 2,000 (rng 48). Writes results/t48/analysis_t48.txt and results/t48/t48_perq.csv."""
import json, glob, re, sys, collections, csv, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
RD = sys.argv[1] if len(sys.argv) > 1 else B + '/results/t48'
out = []
def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
Q = {x['id']: x for x in (json.loads(l) for l in open(B + '/data/lvb_full_stream.jsonl'))}
I = {r['id']: r for r in (json.loads(l) for l in open(B + '/results/t48/inputs.jsonl'))}
R = {}
for f in sorted(glob.glob(RD + '/p*.jsonl')):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        R[r['id']] = r
QO = {}
for f in glob.glob(B + '/results/lvb_captext_old/p*.jsonl'):
    for l in open(f): r = json.loads(l); QO[r['id']] = r['res']['q_only']
ids = sorted(R); vid = {i: Q[i]['video_rel'] for i in ids}
P('rows', len(R), 'of', len(I), '| videos', len(set(vid.values())))
READ = ['full', 'del_line', 'del_rand', 'notime_line', 'notime_all', 'other', 'q_only', 'exp_events', 'exp_wrong', 'exp_near']
def has(k, i): return k in R[i]['res']
def cor(k, i): lg = R[i]['res'][k]; return int(int(np.argmax(lg)) == R[i]['gt'])
def mar(k, i): lg = R[i]['res'][k]; g = R[i]['gt']; return lg[g] - max(lg[:g] + lg[g + 1:])
# ---- reproduction check: q_only vs lvb_captext q_only (other job)
d = [i for i in ids if i in QO]
mx = max(abs(a - b) for i in d for a, b in zip(R[i]['res']['q_only'], QO[i]))
agree = sum(int(np.argmax(R[i]['res']['q_only'])) == int(np.argmax(QO[i])) for i in d)
P(f'q_only reproduction vs lvb_captext_old: {agree}/{len(d)} same argmax, max |logit diff| {mx:.4f}, correctness flips {sum(cor("q_only", i) != int(int(np.argmax(QO[i])) == R[i]["gt"]) for i in d)}')
rep = [i for i in ids if 'full_repeat' in R[i]['res']]
if rep: P(f'full read twice (smoke): {len(rep)} q, max |logit diff| {max(abs(a - b) for i in rep for a, b in zip(R[i]["res"]["full"], R[i]["res"]["full_repeat"])):.4f}')
rng = np.random.default_rng(48); NB = 2000
def boot(pop, f):
    byv = collections.defaultdict(list)
    for i in pop: byv[vid[i]].append(f(i))
    V = list(byv); S = np.array([sum(byv[v]) for v in V], float); N = np.array([len(byv[v]) for v in V], float)
    est = S.sum() / N.sum(); bs = []
    for _ in range(NB):
        k = rng.integers(0, len(V), len(V)); bs.append(S[k].sum() / N[k].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return est, lo, hi, S.sum()
GR = collections.OrderedDict()
GR['钟点题 226（r47 正则）'] = [i for i in ids if I[i]['clock_narrow']]
GR['钟点题 230（含分钟数≥100）'] = [i for i in ids if I[i]['clock_wide']]
GR['钟点题中答案是时刻 23'] = [i for i in ids if I[i]['clock_wide'] and I[i]['ans_time']]
GR['钟点题中问题写了时刻'] = [i for i in ids if I[i]['clock_wide'] and I[i]['qtime']]
GR['非钟点题（所问时刻=标注证据，诊断）'] = [i for i in ids if not I[i]['clock_wide']]
GR['全部'] = ids
P('\n## 正确率（%）')
for g, pop in GR.items():
    P(g, f'n={len(pop)}', ' '.join(f'{k} {100 * np.mean([cor(k, i) for i in pop if has(k, i)]):.1f}' + (f'(n={sum(has(k, i) for i in pop)})' if k == 'other' else '') for k in READ))
CMP = [('full', 'del_line'), ('full', 'del_rand'), ('del_rand', 'del_line'), ('full', 'notime_line'), ('full', 'notime_all'), ('full', 'other'), ('full', 'q_only'),
       ('exp_events', 'full'), ('exp_wrong', 'full'), ('exp_events', 'exp_wrong'), ('exp_near', 'full'), ('other', 'q_only')]
RES = {}
P('\n## 配对差（A − B）：正确率差（分，按视频重采样 95% 区间）| 净多对题数 | 四格（都对/只A/只B/都错）| 翻转率 | 余量均差')
for g, pop0 in GR.items():
    P('###', g)
    for a, b in CMP:
        pop = [i for i in pop0 if has(a, i) and has(b, i)]
        if not pop: continue
        e, lo, hi, s = boot(pop, lambda i: cor(a, i) - cor(b, i))
        ca = collections.Counter((cor(a, i), cor(b, i)) for i in pop)
        em, mlo, mhi, _ = boot(pop, lambda i: mar(a, i) - mar(b, i))
        RES[(g, a, b)] = (e, lo, hi, s, len(pop))
        P(f'{a} − {b} (n={len(pop)}): {100 * e:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | 净 {int(s):+d} | {ca[(1, 1)]}/{ca[(1, 0)]}/{ca[(0, 1)]}/{ca[(0, 0)]} | 翻转 {100 * (ca[(1, 0)] + ca[(0, 1)]) / len(pop):.1f}% | 余量 {em:+.2f} [{mlo:+.2f}, {mhi:+.2f}]')
# ---- lexical check: do the covering-line events / covering lines contain words of the correct option?
STOP = set('the a an and or of to in on at for with by from is are was were be been this that these those it its as into his her their they them he she who what which when where how does do did video'.split())
def toks(s): return set(w for w in re.findall(r'[a-z0-9]+', s.lower()) if len(w) >= 3 and w not in STOP)
def lex(i, text):
    x = Q[i]; qw = toks(x['question']); ow = [toks(o) - qw for o in x['options']]
    uniq = [w - set().union(*[ow[j] for j in range(len(ow)) if j != k]) for k, w in enumerate(ow)]
    tw = toks(text); hit = [len(u & tw) for k, u in enumerate(uniq)]; g = x['gt']
    return 'correct' if hit[g] > max(hit[:g] + hit[g + 1:]) else ('wrong' if max(hit[:g] + hit[g + 1:]) > hit[g] else 'tie')
def cov_text(i, k):
    t = I[i]['texts'][k].split('\n') if k == 'full' else None
    return '\n'.join(t[j] for j in I[i]['cover'])
def ev_text(i):
    full = I[i]['texts']['full'].split('\n'); exp = I[i]['texts']['exp_events'].split('\n')
    return '\n'.join(l for l in exp if l not in set(full))
P('\n## 词面判断（覆盖行 / 换上的原始事件 是否偏向正确选项）与上限的修好题')
pop = GR['钟点题 226（r47 正则）']
LX = {i: (lex(i, cov_text(i, 'full')), lex(i, ev_text(i))) for i in pop}
for nm, ix in [('覆盖行', 0), ('原始事件', 1)]:
    P(nm, dict(collections.Counter(LX[i][ix] for i in pop)))
for lab in ['correct', 'tie', 'wrong']:
    sub = [i for i in pop if LX[i][1] == lab]
    if not sub: continue
    ca = collections.Counter((cor('exp_events', i), cor('full', i)) for i in sub)
    cw = collections.Counter((cor('exp_wrong', i), cor('full', i)) for i in sub)
    P(f'原始事件词面={lab} (n={len(sub)}): 上限 − 完整 修好 {ca[(1, 0)]} 弄错 {ca[(0, 1)]} | 长度对照 − 完整 修好 {cw[(1, 0)]} 弄错 {cw[(0, 1)]}')
# letter prior: predicted-letter distribution
P('\n## 钟点题 226 预测字母分布')
for k in READ:
    pp = [i for i in pop if has(k, i)]
    P(k, dict(sorted(collections.Counter('ABCD'[int(np.argmax(R[i]['res'][k]))] for i in pp).items())))
P('正确字母分布', dict(sorted(collections.Counter('ABCD'[R[i]['gt']] for i in pop).items())))
# tokens
P('\n## 每种读法提示 token 数（钟点题 226，中位 / 最大）')
P({k: (int(np.median([R[i]['ntok'][k] for i in pop if has(k, i)])), int(max(R[i]['ntok'][k] for i in pop if has(k, i)))) for k in READ})
# decision
g = '钟点题 226（r47 正则）'
def tier(main, ctrl=None):
    e, lo, hi, s, n = RES[(g,) + main]
    thr = 4 / n
    if lo > 0:
        if ctrl is None: return '效应显著（对照即本身）'
        c = RES[(g,) + ctrl]
        return '效应显著且对照通过' if c[1] > 0 else '对照不过'
    return '区间太宽测不出' if hi >= thr else f'排除 ≥4 题的效应（上界 {100 * hi:+.1f} 分 < {100 * thr:.1f}）'
P('\n## 预登记判定（钟点题 226）')
P('完整 − 删覆盖行:', tier(('full', 'del_line'), ('del_rand', 'del_line')))
P('完整 − 只删覆盖行时刻:', tier(('full', 'notime_line')))
P('完整 − 全部去时刻:', tier(('full', 'notime_all')))
P('完整 − 别的视频:', tier(('full', 'other')))
P('上限 − 完整:', tier(('exp_events', 'full'), ('exp_events', 'exp_wrong')))
e, lo, hi, s, n = RES[(g, 'exp_events', 'full')]; c = RES[(g, 'exp_events', 'exp_wrong')]
if s < 4: v = f'上限比完整记录净多对 {int(s)} 题 < 4 → 合并规则方向不做'
elif c[1] <= 0: v = f'上限净多对 {int(s)} 题 ≥ 4，但上限 − 长度对照区间含 0 → 来自加长文字，合并规则方向不做'
else: v = f'上限净多对 {int(s)} 题 ≥ 4 且上限 − 长度对照下界 > 0 → 合并无损时有可测收益'
P('合并规则方向:', v)
open(RD + '/analysis_t48.txt', 'w').write('\n'.join(out) + '\n')
with open(RD + '/t48_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo)
    w.writerow(['id', 'video', 'task', 'clock_226', 'clock_230', 'answer_is_time', 'asked_spans_s', 'asked_source', 'cover_lines', 'cover_span_s', 'cover_events', 'lex_cover_line', 'lex_events']
               + [f'correct_{k}' for k in READ] + [f'margin_{k}' for k in READ] + [f'tokens_{k}' for k in READ])
    for i in ids:
        r = I[i]; lx = LX.get(i, ('', ''))
        w.writerow([i, vid[i], r['task'], int(r['clock_narrow']), int(r['clock_wide']), int(r['ans_time']), json.dumps(r['asked']), r['asked_src'], json.dumps(r['cover']), json.dumps(r['cover_span_s']), sum(r['cover_nev']), lx[0], lx[1]]
                   + [cor(k, i) if has(k, i) else '' for k in READ] + [round(mar(k, i), 4) if has(k, i) else '' for k in READ] + [R[i]['ntok'].get(k, '') for k in READ])
print('written')
