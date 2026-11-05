"""ovo-50 analysis (CPU). New streams: results/r50/seed{1,2}/p*.jsonl (readings a = time anchors visual only, b = same stream anchors removed).
References (saved rows, not re-run): ovo-46 results/r46 (a, b; --seed 0), ovo-47 results/r47 (a, b; --seed 0, same per-video seeds),
store A original (lvb_main + lvb_topup reading main; --nseg 0, original seeds). Video bootstrap 2,000; same-stream and cross-run kept apart."""
import json, glob, os, re, sys, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
RD = sys.argv[1] if len(sys.argv) > 1 else B + '/results/r50'
SEEDS = [int(s) for s in (sys.argv[2].split(',') if len(sys.argv) > 2 else ['1', '2'])]
OUTF = RD + '/analysis_r50.txt'; out = []
def P(*a): s = ' '.join(str(x) for x in a); print(s, flush=True); out.append(s)
def rows(f):
    for l in open(f):
        try: yield json.loads(l)
        except Exception: pass
Q = {x['id']: x for x in (json.loads(l) for l in open(B + '/data/lvb_full_stream.jsonl'))}
SUB = set(json.load(open(B + '/analysis_ideation12/gate_ww/subset_lostrate.json')))
P1 = r"\b\d{1,2}:\d{2}(:\d{2})?\b"      # r47_analyze.py / gate_whatwhen.py R6
P2 = r"\b\d{1,3}:\d{2}(:\d{2})?\b"      # widened: minutes >= 100 (contrarian angle)
def isc(x, p): return bool(re.search(p, x['question'])) or sum(bool(re.search(p, o)) for o in x['options']) >= 2
def margin(lg, gt): o = lg[:gt] + lg[gt + 1:]; return lg[gt] - max(o)
R = collections.defaultdict(dict); VID = collections.defaultdict(dict)
def load(tag, pat, readings):
    for f in sorted(glob.glob(pat)):
        for r in rows(f):
            if r.get('kind') == 'q' and 'logits' in r and r['reading'] in readings and r['id'] in Q and Q[r['id']]['video_rel'] in SUB:
                R[tag + r['reading']][r['id']] = r
            elif r.get('kind') == 'video' and r.get('video') in SUB: VID[tag][r['video']] = r
for s in SEEDS: load(f's{s}_', f'{RD}/seed{s}/p*.jsonl', ('a', 'b'))
load('r46_', B + '/results/r46/p*.jsonl', ('a', 'b')); load('r47_', B + '/results/r47/p*.jsonl', ('a', 'b'))
topv = set(l.strip() for l in open(B + '/data/lvb_topup_videos.txt') if l.strip())
for f in glob.glob(B + '/results/lvb_main/store_use_b0_M8192_p*.jsonl') + glob.glob(B + '/results/lvb_topup/store_use_b0_M8192_p*.jsonl'):
    for r in rows(f):
        if r.get('kind') == 'q' and r.get('reading') == 'main' and r['id'] in Q and Q[r['id']]['video_rel'] in SUB:
            if '/lvb_main/' in f and Q[r['id']]['video_rel'] in topv: continue
            R['orig_A'][r['id']] = r
RUNS = [f's{s}' for s in SEEDS] + ['r46', 'r47']
KEYS = [f'{r}_{x}' for r in RUNS for x in ('a', 'b')] + ['orig_A']
P('rows per reading:', {k: len(R[k]) for k in KEYS})
ids = sorted(i for i in Q if Q[i]['video_rel'] in SUB and all(i in R[k] for k in KEYS))
P('questions with every reading:', len(ids), 'of', sum(Q[i]['video_rel'] in SUB for i in Q), '| videos', len(set(Q[i]['video_rel'] for i in ids)))
for s in SEEDS:
    sv = sorted(set(v['seed'] for v in VID[f's{s}_'].values())); P(f'seed{s}: video rows {len(VID[f"s{s}_"])}, per-video seeds {sv[:5]}... gpus {collections.Counter(v.get("gpu") for v in VID[f"s{s}_"].values())}')
vid = {i: Q[i]['video_rel'] for i in ids}
def C(k, i): return R[k][i]['correct']
def Mg(k, i): return margin(R[k][i]['logits'], R[k][i]['gt'])
rng = np.random.default_rng(50); NB = 2000
V_ALL = sorted(set(vid.values())); BS = [rng.integers(0, len(V_ALL), len(V_ALL)) for _ in range(NB)]   # shared resamples (paired across strata)
def boot(pop, f):
    byv = collections.defaultdict(list)
    for i in pop: byv[vid[i]].append(f(i))
    S = np.array([sum(byv[v]) for v in V_ALL], float); N = np.array([len(byv[v]) for v in V_ALL], float)
    est = S.sum() / N.sum(); bs = np.array([S[j].sum() / max(1, N[j].sum()) for j in BS])
    lo, hi = np.percentile(bs, [2.5, 97.5]); return dict(est=est, lo=lo, hi=hi, n=len(pop), sum=S.sum(), bs=bs)
def fa(s): return 'n=%d：%+.1f [%+.1f, %+.1f] 分（%+d 题）' % (s['n'], 100 * s['est'], 100 * s['lo'], 100 * s['hi'], round(s['sum']))
def fm(s): return '%+.3f [%+.3f, %+.3f]' % (s['est'], s['lo'], s['hi'])
def four(k1, k2, pop): c = collections.Counter((C(k1, i), C(k2, i)) for i in pop); return c[(1, 1)], c[(1, 0)], c[(0, 1)], c[(0, 0)]
RES = {}
for cname, pat in (('原正则', P1), ('放宽正则', P2)):
    clock = {i: isc(Q[i], pat) for i in ids}
    CL = [i for i in ids if clock[i]]; NC = [i for i in ids if not clock[i]]
    P(f'\n# 钟点题口径：{cname}（钟点 {len(CL)}，非钟点 {len(NC)}）')
    P('\n## 1 正确率（%）与平均余量')
    for k in KEYS:
        P(f'{k}: 钟点 {100*np.mean([C(k,i) for i in CL]):.1f}（{sum(C(k,i) for i in CL)}/{len(CL)}，余量 {np.mean([Mg(k,i) for i in CL]):+.3f}）| 非钟点 {100*np.mean([C(k,i) for i in NC]):.1f}（{sum(C(k,i) for i in NC)}/{len(NC)}）| 全部 {100*np.mean([C(k,i) for i in ids]):.1f}')
    P('\n## 2 同流：有标记 − 去掉标记（正确率差、余量差、四格 都对/只有标记对/只有去掉对/都错、按视频重采样 2,000 次）')
    for r in RUNS:
        for g, p in (('钟点', CL), ('非钟点', NC), ('全部', ids)):
            sa = boot(p, lambda i: C(r + '_a', i) - C(r + '_b', i)); sm = boot(p, lambda i: Mg(r + '_a', i) - Mg(r + '_b', i)); fl = four(r + '_a', r + '_b', p)
            RES[(cname, 'same', r, g)] = dict(acc=[sa['est'], sa['lo'], sa['hi'], sa['sum']], mar=[sm['est'], sm['lo'], sm['hi']], four=fl)
            P(f'[同流 {r}] {g} | 正确率 {fa(sa)} | 余量 {fm(sm)} | 四格 {fl}')
        # clock - nonclock interaction (paired resamples)
        sc = boot(CL, lambda i: C(r + '_a', i) - C(r + '_b', i)); sn = boot(NC, lambda i: C(r + '_a', i) - C(r + '_b', i)); d = sc['bs'] - sn['bs']
        P(f'[同流 {r}] 钟点 − 非钟点 交互：{100*(sc["est"]-sn["est"]):+.1f} [{100*np.percentile(d,2.5):+.1f}, {100*np.percentile(d,97.5):+.1f}] 分')
        RES[(cname, 'inter', r)] = [sc['est'] - sn['est'], np.percentile(d, 2.5), np.percentile(d, 97.5)]
    NEWR = [f's{s}' for s in SEEDS]
    P(f'\n## 3 新种子合并（每题取 {"、".join(NEWR)} 的 a − b 平均）——主判定')
    for g, p in (('钟点', CL), ('非钟点', NC), ('全部', ids)):
        sa = boot(p, lambda i: np.mean([C(r + '_a', i) - C(r + '_b', i) for r in NEWR])); sm = boot(p, lambda i: np.mean([Mg(r + '_a', i) - Mg(r + '_b', i) for r in NEWR]))
        RES[(cname, 'pooled', g)] = dict(acc=[sa['est'], sa['lo'], sa['hi'], sa['sum']], mar=[sm['est'], sm['lo'], sm['hi']])
        P(f'[合并] {g} | 正确率 %+.1f [%+.1f, %+.1f] 分（每组平均 %+.1f 题）| 余量 {fm(sm)}' % (100 * sa['est'], 100 * sa['lo'], 100 * sa['hi'], sa['sum']))
    sc = boot(CL, lambda i: np.mean([C(r + '_a', i) - C(r + '_b', i) for r in NEWR])); sn = boot(NC, lambda i: np.mean([C(r + '_a', i) - C(r + '_b', i) for r in NEWR])); d = sc['bs'] - sn['bs']
    P(f'[合并] 钟点 − 非钟点 交互：{100*(sc["est"]-sn["est"]):+.1f} [{100*np.percentile(d,2.5):+.1f}, {100*np.percentile(d,97.5):+.1f}] 分')
    RES[(cname, 'inter_pooled')] = [sc['est'] - sn['est'], np.percentile(d, 2.5), np.percentile(d, 97.5)]
    # new seeds vs old seeds: difference in same-stream effect (cross-run)
    so = boot(CL, lambda i: np.mean([C(r + '_a', i) - C(r + '_b', i) for r in NEWR]) - np.mean([C(r + '_a', i) - C(r + '_b', i) for r in ('r46', 'r47')]))
    P(f'[跨运行] 钟点 同流差：新种子合并 − 原种子（ovo-46、ovo-47 平均）{100*so["est"]:+.1f} [{100*so["lo"]:+.1f}, {100*so["hi"]:+.1f}] 分')
    RES[(cname, 'new_minus_old')] = [so['est'], so['lo'], so['hi']]
    P('\n## 4 跨运行：种子本身造成的波动（钟点题；正确率差、翻转占比、四格 前对后）')
    PAIRS = [('r47_b', 'r46_b', '同种子、不同作业'), ('r47_a', 'r46_a', '同种子、不同作业')]
    for s in NEWR:
        PAIRS += [(f'{s}_b', 'r46_b', '新种子（nq 64）'), (f'{s}_b', 'r47_b', '新种子（nq 64）'), (f'{s}_a', 'r46_a', '新种子（nq 64）'), (f'{s}_a', 'r47_a', '新种子（nq 64）'), (f'{s}_b', 'orig_A', '新种子（nq 64），对照为 --nseg 0 原版')]
    if len(NEWR) == 2: PAIRS += [(f'{NEWR[0]}_b', f'{NEWR[1]}_b', '两组新种子之间'), (f'{NEWR[0]}_a', f'{NEWR[1]}_a', '两组新种子之间')]
    PAIRS += [('r46_b', 'orig_A', '原种子，去掉标记 对 --nseg 0 原版')]
    for k1, k2, lab in PAIRS:
        for g, p in (('钟点', CL), ('非钟点', NC)):
            sa = boot(p, lambda i: C(k1, i) - C(k2, i)); fl = four(k1, k2, p)
            RES[(cname, 'cross', k1, k2, g)] = dict(acc=[sa['est'], sa['lo'], sa['hi'], sa['sum']], flip=(fl[1] + fl[2]) / len(p), four=fl)
            P(f'[{lab}] {k1} − {k2} | {g} | {fa(sa)} | 翻转 {fl[1]+fl[2]}/{len(p)} = {100*(fl[1]+fl[2])/len(p):.1f}% | 四格 {fl}')
    P('\n## 5 修好题是否是同一批（钟点题；修好 = a 对、b 错，同流）')
    fix = {r: {i for i in CL if C(r + '_a', i) and not C(r + '_b', i)} for r in RUNS}
    brk = {r: {i for i in CL if C(r + '_b', i) and not C(r + '_a', i)} for r in RUNS}
    for r in RUNS: P(f'{r}: 修好 {len(fix[r])} 弄错 {len(brk[r])} | 修好题 {sorted(fix[r])}')
    old = fix['r46'] | fix['r47']; both_old = fix['r46'] & fix['r47']
    for s in NEWR:
        wrong = [i for i in CL if not C(s + '_b', i)]; e = len(fix[s]) * len([i for i in old if i in wrong]) / max(1, len(wrong))
        P(f'{s}: 修好题与原种子修好题（ovo-46 ∪ ovo-47，共 {len(old)}）重合 {len(fix[s] & old)}（若在本流 b 答错的 {len(wrong)} 题中随机落，期望 {e:.1f}）；与两次都修好的 {len(both_old)} 题重合 {len(fix[s] & both_old)}；原修好题在本流 b 已答对 {len([i for i in old if C(s+"_b", i)])}')
    if len(NEWR) == 2: P(f'两组新种子修好题重合 {len(fix[NEWR[0]] & fix[NEWR[1]])}')
    P('\n## 6 逐视频钟点题净变化（a − b 题数；同流）')
    vs = sorted(set(vid[i] for i in CL), key=lambda v: -sum(1 for i in CL if vid[i] == v))
    P('视频 | 钟点题数 | ' + ' | '.join(RUNS))
    for v in vs:
        pv = [i for i in CL if vid[i] == v]
        P(f'{v} | {len(pv)} | ' + ' | '.join('%+d' % sum(C(r + '_a', i) - C(r + '_b', i) for i in pv) for r in RUNS))
    cors = {}
    for r1 in RUNS:
        x = [sum(C(r1 + '_a', i) - C(r1 + '_b', i) for i in CL if vid[i] == v) for v in vs]; cors[r1] = x
    P('逐视频净变化相关（Pearson）：' + '；'.join(f'{a}-{b} {np.corrcoef(cors[a], cors[b])[0,1]:+.2f}' for k, a in enumerate(RUNS) for b in RUNS[k+1:]))
    if cname == '原正则':
        P('\n## 7 表示层：问题里钟点 token 投向所述时刻 ±15 秒内条目的注意力份额（同流 a − b）')
        for r in RUNS:
            QA = [i for i in CL if isinstance(R[r + '_a'][i].get('att'), dict) and 'vis_near' in R[r + '_a'][i]['att'] and isinstance(R[r + '_b'][i].get('att'), dict) and 'vis_near' in R[r + '_b'][i]['att']]
            if not QA: P(f'{r}: 无注意力测量'); continue
            for key in ('near', 'vis_near', 'cache'):
                s_ = boot(QA, lambda i: R[r + '_a'][i]['att'][key] - R[r + '_b'][i]['att'][key]); P(f'{r} n={len(QA)} {key}: a {np.mean([R[r+"_a"][i]["att"][key] for i in QA]):.5f} b {np.mean([R[r+"_b"][i]["att"][key] for i in QA]):.5f} | a − b {s_["est"]:+.5f} [{s_["lo"]:+.5f}, {s_["hi"]:+.5f}]')
        P('\n## 8 流统计')
        for r in RUNS:
            vv = VID[r + '_']
            if vv: P(f'{r}: 视频 {len(vv)} | 流秒数 {sum(x["sec_stream"] for x in vv.values()):.0f} | 锚点个数中位 {np.median([x["final_n_anchor"] for x in vv.values()]):.0f} | 锚点 token 中位 {np.median([x["final_n_anchor_tok"] for x in vv.values()]):.0f} | 画面条目中位 {np.median([x["final_n_vis_store"] for x in vv.values()]):.0f}')
        # same anchors chosen? compare anchor chunk sets is not saved per video; compare n_anchor per question
clock = {i: isc(Q[i], P1) for i in ids}
keys = ['id', 'video', 'task', 'clock', 'clock_wide', 'gt'] + [p + k for k in KEYS for p in ('correct_', 'margin_')]
with open(RD + '/perq_r50.csv', 'w') as fo:
    fo.write(','.join(keys) + '\n')
    for i in ids:
        row = [i, vid[i], '"' + Q[i]['task'] + '"', int(clock[i]), int(isc(Q[i], P2)), Q[i]['gt']]
        for k in KEYS: row += [C(k, i), round(Mg(k, i), 4)]
        fo.write(','.join(str(t) for t in row) + '\n')
json.dump({'|'.join(map(str, k)): v for k, v in RES.items()}, open(RD + '/res_r50.json', 'w'), default=float)
open(OUTF, 'w').write('\n'.join(out) + '\n'); P('written', OUTF)
