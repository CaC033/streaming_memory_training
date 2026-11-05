"""ovo-47 analysis (CPU). New stream (results/r47/p*.jsonl): a (anchors, visual only), b (anchors removed), a_rec, b_rec (+ ovo-18 saved
2K record, +2K), a_stream (as streamed). References read from saved rows (not re-run): store A original main (lvb_main + lvb_topup, ovo-03
grouped main, same per-video seeds as this stream), ovo-18 main / rec / rec_m (results/lvb_s18). Paired differences, video bootstrap 2,000."""
import json, glob, os, re, sys, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
RD = sys.argv[1] if len(sys.argv) > 1 else B + '/results/r47'
OUTF = RD + '/analysis_r47.txt'; out = []
def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except Exception: pass
Q = {x['id']: x for x in (json.loads(l) for l in open(B + '/data/lvb_full_stream.jsonl'))}
CLK = r"\b\d{1,2}:\d{2}(:\d{2})?\b"     # analysis_ideation12/gate_ww/gate_whatwhen.py R6
def is_clock(x): return bool(re.search(CLK, x['question'])) or sum(bool(re.search(CLK, o)) for o in x['options']) >= 2
SUB = set(json.load(open(B + '/analysis_ideation12/gate_ww/subset_lostrate.json')))
def margin(lg, gt): o = lg[:gt] + lg[gt + 1:]; return lg[gt] - max(o)
R = collections.defaultdict(dict); VID = []
for f in sorted(glob.glob(RD + '/p*.jsonl')):
    for r in rows(f):
        if r.get('kind') == 'q' and 'logits' in r: R[r['reading']][r['id']] = r
        elif r.get('kind') == 'video': VID.append(r)
src = {}
for p, (nm, pat) in enumerate((('main', 'lvb_main'), ('topup', 'lvb_topup'))):
    pass
SI = json.load(open(B + '/r47_seed_index.json'))
topv = set(l.strip() for l in open(B + '/data/lvb_topup_videos.txt') if l.strip())
for f in glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    if not os.path.isfile(f): continue
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('reading') == 'main' and r['id'] in Q:
            if '/lvb_main/' in f and Q[r['id']]['video_rel'] in topv: continue
            R['storeA_orig'][r['id']] = r
for f in glob.glob(B + '/results/lvb_s18/kf_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r['reading'] in ('main', 'rec', 'rec_m'): R['s18_' + r['reading']][r['id']] = r
NEW = ['a', 'b', 'a_rec', 'b_rec', 'a_stream']; REF = ['storeA_orig', 's18_main', 's18_rec', 's18_rec_m']
P('rows per reading:', {k: len(R[k]) for k in NEW + REF})
ids = sorted(i for i in Q if all(i in R[k] for k in NEW + REF))
P('questions with every reading:', len(ids), 'of', len(Q), '| videos', len(set(Q[i]['video_rel'] for i in ids)), '| video rows', len(VID))
def C(k, i): return R[k][i]['correct']
def Mg(k, i): return margin(R[k][i]['logits'], R[k][i]['gt'])
NAMES = {'a': '有时间标记，只看画面', 'b': '同流去掉时间标记，只看画面', 'a_rec': '有时间标记 + 文字记录', 'b_rec': '同流去掉时间标记 + 文字记录',
         'a_stream': '有时间标记，按流内原顺序读', 'storeA_orig': '参照：细节库 A 只看画面（原版，ovo-03 分组主版本）', 's18_main': '参照：细节库 A 只看画面（ovo-18 同次运行）',
         's18_rec': '参照：细节库 A + 文字记录（ovo-18 rec，+2K）', 's18_rec_m': '参照：细节库 A + 文字记录（ovo-18 rec_m，同预算）'}
clock = {i: is_clock(Q[i]) for i in ids}; task = {i: Q[i]['task'] for i in ids}; vid = {i: Q[i]['video_rel'] for i in ids}
GROUPS = [('全部', ids), ('钟点题', [i for i in ids if clock[i]]), ('非钟点题', [i for i in ids if not clock[i]])]
TASKS = sorted(set(task.values()))
GROUPS_T = [('题型 ' + t, [i for i in ids if task[i] == t]) for t in TASKS]
GROUPS_S = [('ovo-46 的 21 个视频', [i for i in ids if vid[i] in SUB]), ('其余 82 个视频', [i for i in ids if vid[i] not in SUB]),
            ('ovo-46 的 21 个视频 钟点题', [i for i in ids if vid[i] in SUB and clock[i]]), ('其余视频 钟点题', [i for i in ids if vid[i] not in SUB and clock[i]])]
rng = np.random.default_rng(47); NB = 2000
def boot(pop, f):
    """mean over questions of f(i) (paired per question); bootstrap over videos. returns est, lo, hi (and sum est)."""
    if not pop: return None
    byv = collections.defaultdict(list)
    for i in pop: byv[vid[i]].append(f(i))
    V = list(byv); S = np.array([sum(byv[v]) for v in V]); N = np.array([len(byv[v]) for v in V])
    est = S.sum() / N.sum(); bs = []
    for _ in range(NB):
        j = rng.integers(0, len(V), len(V)); bs.append(S[j].sum() / N[j].sum())
    lo, hi = np.percentile(bs, [2.5, 97.5]); return dict(est=est, lo=lo, hi=hi, n=len(pop), nv=len(V), sum=S.sum())
def fa(s): return 'n=%d：%+.1f [%+.1f, %+.1f] 分' % (s['n'], 100 * s['est'], 100 * s['lo'], 100 * s['hi']) if s else '—'
def fm(s): return '%+.3f [%+.3f, %+.3f]' % (s['est'], s['lo'], s['hi']) if s else '—'
P('\n## 1 各读法正确率（%）与平均余量')
hdr = '| 读法 | ' + ' | '.join(f'{g}（{len(p)}）' for g, p in GROUPS + GROUPS_T) + ' |'; P(hdr); P('|---' * (1 + len(GROUPS) + len(GROUPS_T)) + '|')
ACC = {}
for k in NEW + REF:
    cells = []
    for g, p in GROUPS + GROUPS_T:
        a = 100 * np.mean([C(k, i) for i in p]); m = np.mean([Mg(k, i) for i in p]); cells.append('%.1f（%+.3f）' % (a, m)); ACC[(k, g)] = a
    P(f'| {NAMES[k]} | ' + ' | '.join(cells) + ' |')
def flips(k1, k2, pop):
    c = collections.Counter((C(k1, i), C(k2, i)) for i in pop); return c[(1, 1)], c[(1, 0)], c[(0, 1)], c[(0, 0)]
COMP = [('a', 'storeA_orig', '跨运行'), ('a', 's18_main', '跨运行'), ('a_rec', 's18_rec', '跨运行'), ('a', 'b', '同流'), ('a_rec', 'b_rec', '同流'),
        ('b_rec', 'b', '同流'), ('a_rec', 'a', '同流'), ('a_rec', 'storeA_orig', '跨运行'), ('b', 'storeA_orig', '跨运行'), ('s18_main', 'storeA_orig', '重跑波动参照'),
        ('s18_rec', 's18_main', 'ovo-18 同流'), ('a', 'a_stream', '同流顺序噪声')]
RES = {}
for gname, glist in (('主比较', GROUPS), ('按题型', GROUPS_T), ('子集偏差', GROUPS_S)):
    P(f'\n## 2 配对差（{gname}；正确率差，按视频重采样 2,000 次，95% 区间；余量差；四格表 都对/只前者对/只后者对/都错；翻转占比）')
    for k1, k2, kind in COMP:
        if gname != '主比较' and (k1, k2) not in (('a', 'storeA_orig'), ('a_rec', 's18_rec'), ('a', 'b'), ('a_rec', 'b_rec'), ('b_rec', 'b'), ('s18_main', 'storeA_orig')): continue
        for g, p in glist:
            if not p: continue
            sa = boot(p, lambda i: C(k1, i) - C(k2, i)); sm = boot(p, lambda i: Mg(k1, i) - Mg(k2, i)); fl = flips(k1, k2, p)
            RES[(k1, k2, g)] = dict(acc=sa, mar=sm, fl=fl)
            P(f'[{kind}] {k1} − {k2} | {g} | 正确率 {fa(sa)}（{int(sa["sum"]):+d} 题）| 余量 {fm(sm)} | 四格 {fl} | 翻转 {100 * (fl[1] + fl[2]) / len(p):.1f}%')
# interaction: (a_rec - b_rec) - (a - b)
P('\n## 3 交互：(有标记+记录 − 去标记+记录) − (有标记 − 去标记)')
for g, p in GROUPS:
    s = boot(p, lambda i: (C('a_rec', i) - C('b_rec', i)) - (C('a', i) - C('b', i))); P(f'{g}: {fa(s)}')
P('\n## 4 时间标记与文字记录各自修好 / 弄错的题（同流：标记 = a 对 b，记录 = b_rec 对 b；跨运行：标记 = a 对 细节库 A 原版，记录 = ovo-18 rec 对 ovo-18 main）')
for lab, (ka, kb), (kr, kr0) in (('同流', ('a', 'b'), ('b_rec', 'b')), ('跨运行', ('a', 'storeA_orig'), ('s18_rec', 's18_main'))):
    for g, p in GROUPS + GROUPS_S:
        fixA = {i for i in p if C(ka, i) and not C(kb, i)}; brkA = {i for i in p if C(kb, i) and not C(ka, i)}
        fixR = {i for i in p if C(kr, i) and not C(kr0, i)}; brkR = {i for i in p if C(kr0, i) and not C(kr, i)}
        both = fixA & fixR; exp = len(fixA) * len(fixR) / len(p)
        # same base? fixes by A are among base-wrong questions; expected overlap if independent among base-wrong (same-stream: same base b)
        if lab == '同流':
            wrong = [i for i in p if not C(kb, i)]; exp = len(fixA) * len(fixR) / max(1, len(wrong))
        tail_ = (f'只有标记修好 {len(fixA - fixR)} | 只有记录修好 {len(fixR - fixA)}（同流时两者基线相同，“一个修好另一个弄错”结构上为 0）' if lab == '同流'
                 else f'标记修好而记录弄错 {len(fixA & brkR)} | 记录修好而标记弄错 {len(fixR & brkA)}')
        P(f'[{lab}] {g}: 标记修好 {len(fixA)} 弄错 {len(brkA)} | 记录修好 {len(fixR)} 弄错 {len(brkR)} | 共同修好 {len(both)}（独立时期望 {exp:.1f}）| 共同弄错 {len(brkA & brkR)} | ' + tail_)
        RES[('overlap', lab, g)] = dict(fixA=len(fixA), brkA=len(brkA), fixR=len(fixR), brkR=len(brkR), both=len(both), exp=exp)
        if lab == '同流':
            fixAR = {i for i in p if C('a_rec', i) and not C('b', i)}
            P(f'        两者同时加（a_rec 对 b）修好 {len(fixAR)} 弄错 {len([i for i in p if C("b", i) and not C("a_rec", i)])}；其中单加标记或单加记录就已修好的 {len(fixAR & (fixA | fixR))}')
P('\n## 5 随机翻转水平（同条件重跑、只改缓存顺序）')
for g, p in GROUPS:
    f1 = flips('s18_main', 'storeA_orig', p); f2 = flips('a', 'a_stream', p); f3 = flips('s18_rec', 's18_rec_m', p)
    P(f'{g}: ovo-18 main 对 原版细节库 A（同条件、不同种子与 GPU）翻转 {f1[1] + f1[2]}/{len(p)} = {100 * (f1[1] + f1[2]) / len(p):.1f}%（{f1[1]} 对 {f1[2]}）| a 对 a_stream（只改顺序）{f2[1] + f2[2]}/{len(p)} = {100 * (f2[1] + f2[2]) / len(p):.1f}%')
# stream stats
if VID:
    P('\n## 6 流统计')
    P('视频行', len(VID), '| 流秒数合计', round(sum(v['sec_stream'] for v in VID), 1), '| 块数合计', sum(v['chunks'] for v in VID), '| 秒/块', round(sum(v['sec_stream'] for v in VID) / sum(v['chunks'] for v in VID), 4))
    na = [R['a'][i]['n_anchor'] for i in ids]; nt = [R['a'][i]['n_anchor_tok'] for i in ids]; tot = [R['a'][i]['n_total'] for i in ids]; ntx = [R['a_rec'][i]['n_text'] for i in ids]
    P('锚点个数 中位 %d [%d, %d]；锚点 token 中位 %d [%d, %d]；总条目 [%d, %d]；记录 token 中位 %d [%d, %d]' % (np.median(na), min(na), max(na), np.median(nt), min(nt), max(nt), min(tot), max(tot), np.median(ntx), min(ntx), max(ntx)))
    ntm = sum(R['a_rec'][i]['n_text'] == R['s18_rec'][i]['n_text'] for i in ids); P('记录 token 数与 ovo-18 rec 相同：%d / %d' % (ntm, len(ids)))

P('\n## 7 表示层：问题中钟点 token 投向所述时刻 ±15 秒内条目的注意力份额（问题里写了钟点、两种读法都有有效测量的题）')
QA = [i for i in ids if isinstance(R['a'][i].get('att'), dict) and 'near' in R['a'][i]['att'] and isinstance(R['b'][i].get('att'), dict) and 'near' in R['b'][i]['att']]
if QA:
    for k in ('a', 'b'):
        P(f'{k}: n {len(QA)} 附近全部条目 均值 {np.mean([R[k][i]["att"]["near"] for i in QA]):.5f} 中位 {np.median([R[k][i]["att"]["near"] for i in QA]):.5f} | 附近视觉条目 均值 {np.mean([R[k][i]["att"]["vis_near"] for i in QA]):.5f} | 投向缓存 {np.mean([R[k][i]["att"]["cache"] for i in QA]):.3f}')
    for key, lab in (('near', '附近全部条目'), ('vis_near', '附近视觉条目'), ('cache', '投向缓存总份额')):
        s_ = boot(QA, lambda i: R['a'][i]['att'][key] - R['b'][i]['att'][key]); P(f'a − b {lab}: {s_["est"]:+.5f} [{s_["lo"]:+.5f}, {s_["hi"]:+.5f}]')
    fx = [i for i in QA if C('a', i) and not C('b', i)]
    if fx: P(f'标记修好的题（{len(fx)}）上 a − b 附近视觉条目 {np.mean([R["a"][i]["att"]["vis_near"] - R["b"][i]["att"]["vis_near"] for i in fx]):+.5f}')
# per-question csv
keys = ['id', 'video', 'task', 'clock', 'ovo46_subset', 'gt'] + [p + k for k in NEW + REF for p in ('correct_', 'margin_')] + ['n_anchor', 'n_anchor_tok', 'n_text']
with open(RD + '/perq_r47.csv', 'w') as fo:
    fo.write(','.join(keys) + '\n')
    for i in ids:
        row = [i, vid[i], '"' + task[i] + '"', int(clock[i]), int(vid[i] in SUB), Q[i]['gt']]
        for k in NEW + REF: row += [C(k, i), round(Mg(k, i), 4)]
        row += [R['a'][i]['n_anchor'], R['a'][i]['n_anchor_tok'], R['a_rec'][i]['n_text']]
        fo.write(','.join(str(t) for t in row) + '\n')
json.dump({'|'.join(map(str, k)): v for k, v in RES.items()}, open(RD + '/res_r47.json', 'w'), default=float)
open(OUTF, 'w').write('\n'.join(out) + '\n'); P('written', OUTF)
