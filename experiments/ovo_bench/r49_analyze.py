"""ovo-49 analysis (CPU). Same stream (results/r49/p*.jsonl, ovo_stream49.py --nseg 0): a (visual only), a_rec (full ovo-18 record),
a_rec_nt (all video times removed), a_rec_tc (only sentences with in-body times + line-start spans), a_rec_nh (line-start spans removed
only = ovo-21 notime), a_stream (as streamed). References from saved rows: store A original (lvb_main + lvb_topup), ovo-18 main / rec,
ovo-21 main / rec / notime (results/r21/lvb_p*). Paired differences, video bootstrap 2,000."""
import json, glob, os, re, sys, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
sys.path.insert(0, B); import r49_text as RT
RD = sys.argv[1] if len(sys.argv) > 1 else B + '/results/r49'
OUTF = RD + '/analysis_r49.txt'; out = []
def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except Exception: pass
Q = {x['id']: x for x in (json.loads(l) for l in open(B + '/data/lvb_full_stream.jsonl'))}
CLK = r"\b\d{1,2}:\d{2}(:\d{2})?\b"      # r47_analyze.py (main rule, 226 q)
CLK3 = r"\b\d{1,3}:\d{2}(:\d{2})?\b"     # also minutes >= 100
def is_clock(x, pat=CLK): return bool(re.search(pat, x['question'])) or sum(bool(re.search(pat, o)) for o in x['options']) >= 2
def margin(lg, gt): o = lg[:gt] + lg[gt + 1:]; return lg[gt] - max(o)
R = collections.defaultdict(dict); VID = []
for f in sorted(glob.glob(RD + '/p*.jsonl')):
    for r in rows(f):
        if r.get('kind') == 'q' and 'logits' in r: R[r['reading']][r['id']] = r
        elif r.get('kind') == 'video': VID.append(r)
topv = set(l.strip() for l in open(B + '/data/lvb_topup_videos.txt') if l.strip())
for f in glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('reading') == 'main' and r['id'] in Q:
            if '/lvb_main/' in f and Q[r['id']]['video_rel'] in topv: continue
            R['storeA_orig'][r['id']] = r
for f in glob.glob(B + '/results/lvb_s18/kf_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r['reading'] in ('main', 'rec'): R['s18_' + r['reading']][r['id']] = r
for f in glob.glob(B + '/results/r21/lvb_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and 'logits' in r and r['reading'] in ('main', 'rec', 'notime') and r['id'] in Q: R['r21_' + r['reading']][r['id']] = r
NEW = ['a', 'a_rec', 'a_rec_nt', 'a_rec_tc', 'a_rec_nh', 'a_stream']; REF = ['storeA_orig', 's18_main', 's18_rec', 'r21_main', 'r21_rec', 'r21_notime']
P('rows per reading:', {k: len(R[k]) for k in NEW + REF})
ids = sorted(i for i in Q if all(i in R[k] for k in NEW))
P('questions with every new reading:', len(ids), 'of', len(Q), '| videos', len(set(Q[i]['video_rel'] for i in ids)), '| video rows', len(VID))
def C(k, i): return R[k][i]['correct']
def Mg(k, i): return margin(R[k][i]['logits'], R[k][i]['gt'])
NAMES = {'a': '(a) 只看画面', 'a_rec': '(b) + 完整记录', 'a_rec_nt': '(c) + 去掉全部时间的记录', 'a_rec_tc': '(d) + 只留带时刻句子的记录',
         'a_rec_nh': '(e) + 只删行首时间段的记录', 'a_stream': '只看画面，流内原顺序', 'storeA_orig': '参照：细节库 A 原版（ovo-03）',
         's18_main': '参照：ovo-18 只看画面', 's18_rec': '参照：ovo-18 rec', 'r21_main': '参照：ovo-21 只看画面', 'r21_rec': '参照：ovo-21 rec',
         'r21_notime': '参照：ovo-21 去行首时间'}
clock = {i: is_clock(Q[i]) for i in ids}; clock3 = {i: is_clock(Q[i], CLK3) for i in ids}
task = {i: Q[i]['task'] for i in ids}; vid = {i: Q[i]['video_rel'] for i in ids}
nvt = {i: R['a_rec_nh'][i].get('n_vt', 0) for i in ids}
# question-stated times vs in-body record times (+-30 s)
REC = {}
def qsecs(i):
    x = Q[i]; s = []
    for txt in [x['question']] + list(x['options']):
        for m in re.finditer(CLK3, txt):
            p = [int(t) for t in m.group(0).split(':')]; s.append(p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1])
    return s
def rec_secs(v):
    if v not in REC:
        t = json.load(open(f'{B}/results/lvb_s18/rec/{v}.json'))['record']; s = []
        for l in t.split('\n'):
            m = RT.HEAD.match(l)
            if not m: continue
            for tok in RT.video_times(m[2])[0]:
                p = [int(u) for u in tok.split(':')]; s.append(p[0] * 3600 + p[1] * 60 + p[2] if len(p) == 3 else p[0] * 60 + p[1])
        REC[v] = s
    return REC[v]
near = {i: any(abs(a - b) <= 30 for a in qsecs(i) for b in rec_secs(vid[i])) for i in ids}
GROUPS = [('全部', ids), ('钟点题', [i for i in ids if clock[i]]), ('非钟点题', [i for i in ids if not clock[i]]),
          ('钟点题（含≥100 分钟）', [i for i in ids if clock3[i]]), ('非钟点题（含≥100 分钟口径）', [i for i in ids if not clock3[i]])]
GROUPS_T = [('题型 ' + t, [i for i in ids if task[i] == t]) for t in sorted(set(task.values()))]
GROUPS_S = [('记录正文有时刻的题', [i for i in ids if nvt[i] > 0]), ('记录正文无时刻的题', [i for i in ids if nvt[i] == 0]),
            ('钟点题 且 记录正文有离所问时刻 ±30 秒的时刻', [i for i in ids if clock[i] and near[i]]),
            ('钟点题 且 记录正文没有 ±30 秒内的时刻', [i for i in ids if clock[i] and not near[i]])]
rng = np.random.default_rng(49); NB = 2000
def boot(pop, f):
    if not pop: return None
    byv = collections.defaultdict(list)
    for i in pop: byv[vid[i]].append(f(i))
    V = list(byv); S = np.array([sum(byv[v]) for v in V]); N = np.array([len(byv[v]) for v in V])
    est = S.sum() / N.sum(); bs = []
    for _ in range(NB):
        j = rng.integers(0, len(V), len(V)); bs.append(S[j].sum() / N[j].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return dict(est=est, lo=lo, hi=hi, n=len(pop), nv=len(V), sum=S.sum())
def boot_inter(p1, p2, f):
    """(mean f over p1) - (mean f over p2), videos resampled jointly"""
    V = sorted(set(vid[i] for i in p1 + p2)); ix = {v: k for k, v in enumerate(V)}
    S1 = np.zeros(len(V)); N1 = np.zeros(len(V)); S2 = np.zeros(len(V)); N2 = np.zeros(len(V))
    for i in p1: S1[ix[vid[i]]] += f(i); N1[ix[vid[i]]] += 1
    for i in p2: S2[ix[vid[i]]] += f(i); N2[ix[vid[i]]] += 1
    est = S1.sum() / N1.sum() - S2.sum() / N2.sum(); bs = []
    for _ in range(NB):
        j = rng.integers(0, len(V), len(V))
        if N1[j].sum() == 0 or N2[j].sum() == 0: continue
        bs.append(S1[j].sum() / N1[j].sum() - S2[j].sum() / N2[j].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return dict(est=est, lo=lo, hi=hi, n=len(p1) + len(p2), nv=len(V), sum=0)
def fa(s): return 'n=%d：%+.1f [%+.1f, %+.1f] 分' % (s['n'], 100 * s['est'], 100 * s['lo'], 100 * s['hi']) if s else '—'
def fm(s): return '%+.3f [%+.3f, %+.3f]' % (s['est'], s['lo'], s['hi']) if s else '—'
P('\n## 1 各读法正确率（%）与平均余量')
G1 = GROUPS + GROUPS_S
P('| 读法 | ' + ' | '.join(f'{g}（{len(p)}）' for g, p in G1) + ' |'); P('|---' * (1 + len(G1)) + '|')
for k in NEW + REF:
    cells = []
    for g, p in G1:
        pp = [i for i in p if i in R[k]]
        cells.append('%.1f（%+.3f）' % (100 * np.mean([C(k, i) for i in pp]), np.mean([Mg(k, i) for i in pp])) if pp and len(pp) == len(p) else ('%.1f（n=%d）' % (100 * np.mean([C(k, i) for i in pp]), len(pp)) if pp else '—'))
    P(f'| {NAMES[k]} | ' + ' | '.join(cells) + ' |')
P('\n题型正确率（%）'); P('| 读法 | ' + ' | '.join(f'{g}（{len(p)}）' for g, p in GROUPS_T) + ' |'); P('|---' * (1 + len(GROUPS_T)) + '|')
for k in NEW[:5]: P(f'| {NAMES[k]} | ' + ' | '.join('%.1f' % (100 * np.mean([C(k, i) for i in p])) for g, p in GROUPS_T) + ' |')
def flips(k1, k2, pop):
    c = collections.Counter((C(k1, i), C(k2, i)) for i in pop); return c[(1, 1)], c[(1, 0)], c[(0, 1)], c[(0, 0)]
SAME = [('a_rec', 'a_rec_nt'), ('a_rec', 'a_rec_nh'), ('a_rec_nh', 'a_rec_nt'), ('a_rec_nt', 'a'), ('a_rec_tc', 'a'), ('a_rec', 'a'),
        ('a_rec_nh', 'a'), ('a_rec_tc', 'a_rec'), ('a_rec_tc', 'a_rec_nt'), ('a', 'a_stream')]
CROSS = [('a', 'storeA_orig'), ('a', 's18_main'), ('a_rec', 's18_rec'), ('a_rec_nh', 'r21_notime'), ('a_rec', 'r21_rec'),
         ('r21_notime', 'r21_rec'), ('s18_rec', 's18_main'), ('s18_main', 'storeA_orig')]
RES = {}
for lab, comps, glist in (('同流', SAME, GROUPS + GROUPS_S), ('同流 按题型', [('a_rec', 'a_rec_nt'), ('a_rec_nt', 'a'), ('a_rec', 'a')], GROUPS_T),
                          ('跨运行', CROSS, GROUPS[:3])):
    P(f'\n## 2 配对差（{lab}；正确率差，按视频重采样 2,000 次，95% 区间；余量差；四格 都对/只前者对/只后者对/都错；翻转占比）')
    for k1, k2 in comps:
        for g, p in glist:
            pp = [i for i in p if i in R[k1] and i in R[k2]]
            if not pp: continue
            sa = boot(pp, lambda i: C(k1, i) - C(k2, i)); sm = boot(pp, lambda i: Mg(k1, i) - Mg(k2, i)); fl = flips(k1, k2, pp)
            RES[(lab, k1, k2, g)] = dict(acc=sa, mar=sm, fl=fl)
            P(f'[{lab}] {k1} − {k2} | {g} | 正确率 {fa(sa)}（{int(sa["sum"]):+d} 题）| 余量 {fm(sm)} | 四格 {fl} | 翻转 {100 * (fl[1] + fl[2]) / len(pp):.1f}%')
P('\n## 3 交互（钟点题的差 − 非钟点题的差，视频联合重采样）')
for k1, k2 in [('a_rec', 'a_rec_nt'), ('a_rec', 'a_rec_nh'), ('a_rec_nh', 'a_rec_nt'), ('a_rec_nt', 'a'), ('a_rec_tc', 'a'), ('a_rec', 'a')]:
    for lab, cl in (('主口径', clock), ('含≥100 分钟', clock3)):
        p1 = [i for i in ids if cl[i]]; p2 = [i for i in ids if not cl[i]]
        s = boot_inter(p1, p2, lambda i: C(k1, i) - C(k2, i)); sm = boot_inter(p1, p2, lambda i: Mg(k1, i) - Mg(k2, i))
        RES[('inter', k1, k2, lab)] = dict(acc=s, mar=sm)
        P(f'{k1} − {k2} | {lab} | 正确率 {100 * s["est"]:+.1f} [{100 * s["lo"]:+.1f}, {100 * s["hi"]:+.1f}] 分 | 余量 {fm(sm)}')
P('\n## 4 判定（预登记：M1 = 钟点题 (b)−(c)；M2 = M1 − 非钟点题 (b)−(c)）')
for lab, gname in (('主口径', '钟点题'), ('含≥100 分钟', '钟点题（含≥100 分钟）')):
    m1 = RES[('同流', 'a_rec', 'a_rec_nt', gname)]['acc']; m2 = RES[('inter', 'a_rec', 'a_rec_nt', lab)]['acc']
    if m1['lo'] > 0 and m2['lo'] > 0: v = '第一档：效应显著且对照通过'
    elif m1['lo'] > 0: v = '第二档：对照不过（非钟点题也同样变化）'
    elif m1['hi'] < 0: v = '反向：去掉时刻更好（M1 上界 < 0）'
    else: v = '第三档：区间太宽测不出'
    RES[('verdict', lab)] = v
    P(f'{lab}: M1 {100 * m1["est"]:+.1f} [{100 * m1["lo"]:+.1f}, {100 * m1["hi"]:+.1f}] 分（{int(m1["sum"]):+d} 题，n={m1["n"]}）；M2 {100 * m2["est"]:+.1f} [{100 * m2["lo"]:+.1f}, {100 * m2["hi"]:+.1f}] 分 → {v}')
P('\n## 5 随机翻转水平')
for g, p in GROUPS[:3]:
    f2 = flips('a', 'a_stream', p); pp = [i for i in p if i in R['s18_main'] and i in R['storeA_orig']]; f1 = flips('s18_main', 'storeA_orig', pp)
    pq = [i for i in p if i in R['s18_rec']]; f3 = flips('a_rec', 's18_rec', pq)
    P(f'{g}: a 对 a_stream（只改顺序）{f2[1] + f2[2]}/{len(p)} = {100 * (f2[1] + f2[2]) / len(p):.1f}% | ovo-18 main 对 原版（不同运行）{100 * (f1[1] + f1[2]) / max(1, len(pp)):.1f}% | (b) 对 ovo-18 rec（同条件不同作业）{f3[1] + f3[2]}/{len(pq)} = {100 * (f3[1] + f3[2]) / max(1, len(pq)):.1f}%')
P('\n## 6 文字长度（token，每题 n_text）与正文时刻数')
for k in ('a_rec', 'a_rec_nh', 'a_rec_nt', 'a_rec_tc'):
    nt = np.array([R[k][i]['n_text'] for i in ids]); P(f'{NAMES[k]}: 中位 {np.median(nt):.0f} [{nt.min()}, {nt.max()}]，均值 {nt.mean():.0f}' + (f'；正文视频时刻 中位 {np.median([R[k][i].get("n_vt", 0) for i in ids]):.0f}' if k != 'a_rec' else ''))
P('记录 token 与 ovo-18 rec 相同：%d / %d' % (sum(R['a_rec'][i]['n_text'] == R['s18_rec'][i]['n_text'] for i in ids if i in R['s18_rec']), sum(i in R['s18_rec'] for i in ids)))
P('钟点题中 记录正文有离所问时刻 ±30 秒的时刻：%d / %d' % (sum(near[i] for i in ids if clock[i]), sum(clock[i] for i in ids)))
if VID:
    P('视频行', len(VID), '| 流秒数合计', round(sum(v['sec_stream'] for v in VID), 1), '| 块数合计', sum(v['chunks'] for v in VID), '| GPU', dict(collections.Counter(v['gpu'] for v in VID)))
P('\n## 7 钟点题上 (b) 对、(c) 错 与 (c) 对、(b) 错 的题')
for nm, cond in (('b 对 c 错', lambda i: C('a_rec', i) and not C('a_rec_nt', i)), ('c 对 b 错', lambda i: C('a_rec_nt', i) and not C('a_rec', i))):
    L = [i for i in ids if clock[i] and cond(i)]
    P(f'{nm}: {len(L)} 题；其中记录有 ±30 秒内时刻 {sum(near[i] for i in L)}；只看画面已对 {sum(C("a", i) for i in L)}；ids {L}')
keys = ['id', 'video', 'task', 'clock', 'clock3', 'near_time_30s', 'n_vt', 'gt'] + [p + k for k in NEW + REF for p in ('correct_', 'margin_')] + ['n_text_' + k for k in ('a_rec', 'a_rec_nh', 'a_rec_nt', 'a_rec_tc')]
with open(RD + '/perq_r49.csv', 'w') as fo:
    fo.write(','.join(keys) + '\n')
    for i in ids:
        row = [i, vid[i], '"' + task[i] + '"', int(clock[i]), int(clock3[i]), int(near[i]), nvt[i], Q[i]['gt']]
        for k in NEW + REF: row += ([C(k, i), round(Mg(k, i), 4)] if i in R[k] else ['', ''])
        row += [R[k][i]['n_text'] for k in ('a_rec', 'a_rec_nh', 'a_rec_nt', 'a_rec_tc')]
        fo.write(','.join(str(t) for t in row) + '\n')
json.dump({'|'.join(map(str, k)): v for k, v in RES.items()}, open(RD + '/res_r49.json', 'w'), default=float, ensure_ascii=False)
open(OUTF, 'w').write('\n'.join(out) + '\n'); P('written', OUTF)
