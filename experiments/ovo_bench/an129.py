"""ovo-129 summary (the report copies these tables). Inputs: results/r129/data_info.json, L/{log,val}.jsonl, selected.json, smoke_checks.json,
eval/<lora>_ev_{lvb,val}.jsonl, eval/<lora>_ms_val.jsonl, eval/<lora>_ms_lvb_<video>.jsonl (m129.py --mode eval), full/<video>.jsonl (m129f.py);
results/r123/lvb for the detail-store-wrong lists (152: detail store alone wrong in the original option order; 131: wrong after summing the four
orders). Scoring: original option order (main) and the cyclic orders' scores summed. Intervals: bootstrap over clusters (LVBench 20 videos;
validation: the questions' source videos), seed 129, 5,000 draws, 2.5 / 97.5 percentiles of the resampled sum of differences.
Probe: gm[layer][group] = attention of the last prompt token on that group's 10 entries (8 heads averaged), original order, own read. Evidence
share / uniform = (evidence groups' share of the section's attention) / (evidence groups / groups), averaged over the 6 layers; top-1 = an evidence
group has the largest attention after normalising each layer's section attention to 1 and averaging the layers; questions whose evidence covers
every group are left out of the probe."""
import json, os, glob, numpy as np, collections
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r129'; L = []; P = L.append
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
def right(lg, gt, w, avg, n=4):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n)
    for k in range(n):
        sc = lg[f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == gt)
def rows(pat):
    Q, M = {}, []
    for f in sorted(glob.glob(pat)):
        for r in map(json.loads, open(f)):
            if r.get('kind') == 'q': Q[str(r['id'])] = r
            else: M.append(r)
    return Q, M
class Boot:
    def __init__(s, cl): s.cl = np.asarray(cl); s.n = int(s.cl.max()) + 1; s.DR = np.random.default_rng(129).integers(0, s.n, (5000, s.n))
    def __call__(s, d, m=None):
        d = np.asarray(d, float) * (1 if m is None else m); pv = np.bincount(s.cl, weights=d, minlength=s.n); b = pv[s.DR].sum(1); return d.sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def probe(Q, ids, lay):
    rat, top, ch = [], [], []
    for i in ids:
        r = Q[i]; a = (r.get('att') or {}).get(lay)
        if not a: continue
        gm = np.array(a['gm'], float); ng = gm.shape[1]; ev = [g for g in (r['ev_groups'] if lay == 'M' else r['ev_segs']) if g < ng]
        if not ev or len(ev) >= ng: continue
        sh = gm[:, ev].sum(1) / np.maximum(gm.sum(1), 1e-30); rat.append(float(np.mean(sh / (len(ev) / ng)))); nm = (gm / np.maximum(gm.sum(1, keepdims=True), 1e-30)).mean(0); top.append(int(int(np.argmax(nm)) in ev)); ch.append(len(ev) / ng)
    return (f'{np.mean(rat):.2f}', f'{np.mean(top):.3f}', f'{np.mean(ch):.3f}', len(rat)) if rat else ('–', '–', '–', 0)
LN = {'new': '新 LoRA（ovo-129，最后一步）', 'old': '旧 LoRA（ovo-126）', 'best': '新 LoRA（验证最好的一步）', 'N': '新 LoRA（ovo-129，最后一步）', 'O': '旧 LoRA（ovo-126）', 'Nb': '新 LoRA（验证最好的一步）'}
P('# ovo-129 汇总（an129.py 输出）'); P('')
# ---------------- 1 data and training
if os.path.exists(f'{R}/data_info.json'):
    D = json.load(open(f'{R}/data_info.json')); P('## 1 数据'); P('')
    P(f"- 找句子：Vript {D['vript_streams']} 条流、{D['vript_segments']} 段、{D['vript_videos']} 个源视频。提示词（原文）：{json.dumps(D['prompt_sentence'], ensure_ascii=False)}，句子作为续写逐词计分。")
    P(f"- 难题问答：VideoMarathon 训练题 {D['qa_questions']} 道，只给问题（原选项顺序）答对 {D['qa_qonly_right']} 道，剩下答错的 {D['qa_hard']} 道用于训练（{D['qa_hard_videos']} 个视频；证据段数分布 {D['qa_hard_nev']}）；换入的别的视频取自 {D['neg_pool_videos']} 个训练视频。")
    v = D['vript_val']; P(f"- 找句子的验证集：ovo-124 的 {v['items']} 个 Vript 验证片段（每段一句），每段最多试 8 个窗口，按同样的 0.05 规则留下 {v['kept']} 个样本（试了 {v['tried_items']} 段、{v['draws']} 个窗口；{v['streams']} 条流、{v['videos']} 个源视频；窗口平均 {v['n_mean']:.1f} 段）。"); P('')
G = [json.loads(l) for l in open(f'{R}/L/log.jsonl')] if os.path.exists(f'{R}/L/log.jsonl') else []; V = {}
if os.path.exists(f'{R}/L/val.jsonl'):
    for r in map(json.loads, open(f'{R}/L/val.jsonl')): V[r['step']] = r
if G:
    HY = json.load(open(f'{R}/data_info.json'))['hyper']; bs_s = HY['bs_s']; bs_q = HY['bs_q']; P('## 2 训练过程'); P('')
    P(f"{len(G)} 次更新，每次 {bs_s} 个句子样本 + {bs_q} 个问答样本；作业 {'、'.join(sorted(set(x['job'] for x in G)))}；GPU {'、'.join(sorted(set(x['gpu'].replace('NVIDIA ', '') for x in G)))}；每次更新平均 {np.mean([x['sec'] for x in G]):.2f} 秒；窗口平均 {np.mean([x['nseg_s'] for x in G]) / bs_s:.1f} 段（句子）/ {np.mean([x['nseg_q'] for x in G]) / bs_q:.1f} 段（问答）。句子筛选留下的比例（留下的样本 ÷ 抽的次数）：{len(G) * bs_s / sum(x['tries'] for x in G):.3f}。"); P('')
    P('| 更新 | 句子的平均交叉熵 | LL_真 − LL_换（平均） | 训练批里真 > 换的比例 | 问答交叉熵 | 问答 KL | 训练题答对率：全窗口 / 证据换掉 / 只给问题 | 验证：找句子正确率（真 > 换） | 验证 209 题多段：本 / 别 / 只给问题 | 本 − 别 |'); P('|---|---|---|---|---|---|---|---|---|---|')
    for s in sorted(V):
        w = [x for x in G if s - 250 < x['step'] <= s]; v = V[s]
        a = (f"{np.mean([x['ce_s'] for x in w]):.3f} | {np.mean([x['dll'] for x in w]):+.2f} | {sum(x['find'] for x in w) / (len(w) * bs_s):.3f} | {np.mean([x['ce_q'] for x in w]):.3f} | {np.mean([x['kl_q'] for x in w]):.4f} | {sum(x['q_own'] for x in w) / (len(w) * bs_q):.3f} / {sum(x['q_swap'] for x in w) / (len(w) * bs_q):.3f} / {sum(x['q_none'] for x in w) / (len(w) * bs_q):.3f}" if w else '– | – | – | – | – | –')
        P(f"| {s} | {a} | {v['find_acc']:.3f}（{v['find_n']} 个） | {v['own']} / {v['other']} / {v['none']} | {v['own_minus_other']:+d} |")
    P('')
    if os.path.exists(f'{R}/selected.json'): sj = json.load(open(f'{R}/selected.json')); P(f"验证最好的一步（按验证 209 题的 本 − 别，并列看找句子正确率）：第 {sj['best_step']} 次更新（本 − 别 {sj['best_diff']:+d}，找句子 {sj['best_find']:.3f}）；最后一步 第 {sj['final_step']} 次（{sj['final_diff']:+d}，{sj['final_find']:.3f}）。" + ('两者不同，评测另加一行。' if sj['best_step'] != sj['final_step'] else '两者相同，不另加行。')); P('')
# ---------------- helpers for the comparison tables
DS, _ = rows(f'{B}/results/r123/lvb/*.jsonl')
def table(QS, names, own, oth, non, cl, ids, EST=None, tag='', d152=None):
    bt = Boot(cl); out = {}
    for avg, title in ((False, '原选项顺序（主数）'), (True, '各种选项顺序分数相加')):
        P(f'**{title}**'); P(''); P('| LoRA | 不放片段 | 本 | 别 | 本 − 不放 | 本 − 别 | 本对别错 / 本错别对 |' + (' 细节库答错的 152 题：本 / 别 |' if d152 is not None else '')); P('|---|---|---|---|---|---|---|' + ('---|' if d152 is not None else '')); X = {}
        for nm in names:
            Q = QS[nm]; a = np.array([right(Q[i]['lg'], Q[i]['gt'], own, avg, Q[i].get('n_opt', 4)) for i in ids]); b = np.array([right(Q[i]['lg'], Q[i]['gt'], oth, avg, Q[i].get('n_opt', 4)) for i in ids]); z = np.array([right(Q[i]['lg'], Q[i]['gt'], non, avg, Q[i].get('n_opt', 4)) for i in ids]); X[nm] = (a, b, z)
            if EST is not None: EST[(tag, avg, nm)] = (bt(a - z), bt(a - b))
            P(f"| {LN[nm]} | {z.sum()} | {a.sum()} | {b.sum()} | {f3(bt(a - z))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} |" + (f" {int((a * d152).sum())} / {int((b * d152).sum())} |" if d152 is not None else ''))
        P('')
        for nm in [n_ for n_ in names if n_ != 'old' and 'old' in X]:
            ref = 'old'; a, b, z = X[nm]; a2, b2, z2 = X[ref]
            if EST is not None: EST[(tag, avg, nm, 'vs')] = bt((a - b) - (a2 - b2))
            P(f"{LN[nm]} 减 {LN[ref]}：本 {f3(bt(a - a2))}；别 {f3(bt(b - b2))}；（本 − 别）{f3(bt((a - b) - (a2 - b2)))}。")
        P('')
    return X
EST = {}; NAMES = [n for n in ('new', 'best', 'old') if glob.glob(f'{R}/eval/{n}_ms_lvb_*.jsonl')]
# ---------------- 3 multi-segment, no detail store
if NAMES:
    QS = {n: rows(f'{R}/eval/{n}_ms_lvb_*.jsonl')[0] for n in NAMES}; ids = sorted(QS[NAMES[0]], key=int); vids = sorted(set(QS[NAMES[0]][i]['video'] for i in ids)); cl = [vids.index(QS[NAMES[0]][i]['video']) for i in ids]
    D152 = np.array([int(int(np.argmax(DS[i]['lg']['r0@o0'])) != DS[i]['gt']) for i in ids]); i51 = [i for i in ids if QS[NAMES[0]][i]['in51']]; cl51 = [vids.index(QS[NAMES[0]][i]['video']) for i in i51]; M0 = rows(f'{R}/eval/{NAMES[0]}_ms_lvb_*.jsonl')[1]
    P('## 3 多段、没有细节库（LVBench；每段从提示前缀的状态单独写，问题在所有槽位之后）'); P('')
    P(f"“本” = 本视频的段；“别” = 下一个视频的段按比例对到同样的槽位；“不放片段” = 只给问题。作业 {'、'.join(sorted(set(m['job'] for m in M0)))}；GPU {'、'.join(sorted(set(m['gpu'].replace('NVIDIA ', '') for m in M0)))}；视频的段数 {min(m['T'] for m in M0)}–{max(m['T'] for m in M0)}。区间按 20 个视频。"); P('')
    P(f'### 3a 前 51 段、不合并：证据在 1,530 秒前结束的 {len(i51)} 题（{len(set(cl51))} 个视频）'); P(''); table(QS, NAMES, 'U:own', 'U:other', 'none', cl51, i51, EST, 'U', np.array([D152[ids.index(i)] for i in i51]))
    P(f'### 3b 全部段按系统规则合并成 51 组：{len(ids)} 题'); P(''); table(QS, NAMES, 'M:own', 'M:other', 'none', cl, ids, EST, 'M', D152)
    P('### 3c 证据段拿到的注意力（原选项顺序，读本视频；最后一个提示 token）'); P(''); P('| 读法 | LoRA | 证据组的注意力份额 ÷ 均匀 | 证据组排第一的比例 | 随机水平 | 题数 |'); P('|---|---|---|---|---|---|')
    for lay, nm_, ii in (('U', '前 51 段不合并', i51), ('M', '合并成 51 组', ids)):
        for n in NAMES: a = probe(QS[n], ii, lay); P(f'| {nm_} | {LN[n]} | {a[0]} | {a[1]} | {a[2]} | {a[3]} |')
    P('')
NV = [n for n in ('new', 'best', 'old') if os.path.exists(f'{R}/eval/{n}_ms_val.jsonl')]
if NV:
    QS = {n: rows(f'{R}/eval/{n}_ms_val.jsonl')[0] for n in NV}; ids = sorted(QS[NV[0]]); stems = sorted(set(QS[NV[0]][i]['stem'] for i in ids)); cl = [stems.index(QS[NV[0]][i]['stem']) for i in ids]
    P(f'### 3d 验证 {len(ids)} 题（{len(stems)} 个源视频聚类）：该题所在验证流的全部段在场（不合并，{min(QS[NV[0]][i]["T"] for i in ids)}–{max(QS[NV[0]][i]["T"] for i in ids)} 段），“别” = 配对流的段'); P(''); table(QS, NV, 'own', 'other', 'none', cl, ids, EST, 'V')
    P('| LoRA | 证据段的注意力份额 ÷ 均匀 | 证据段排第一的比例 | 随机水平 | 题数 |'); P('|---|---|---|---|---|')
    for n in NV: a = probe(QS[n], ids, 'U'); P(f'| {LN[n]} | {a[0]} | {a[1]} | {a[2]} | {a[3]} |')
    P('')
# ---------------- 3e sentence finding on validation, by window size
NFV = [n for n in ('zero', 'old', 'new', 'best') if os.path.exists(f'{R}/eval/{n}_fv.jsonl')]
if NFV:
    LNF = dict(LN, zero='LoRA 为零（只有 B2 投影层）'); FV = {n: rows(f'{R}/eval/{n}_fv.jsonl') for n in NFV}; m0 = FV[NFV[0]][1][0]
    P('### 3e 找句子（Vript 验证流；真窗口的句子对数似然高于换掉第 j 段后的比例），按窗口大小'); P('')
    P(f"样本：ovo-124 的 {m0['val']['items']} 个验证片段各试最多 24 个窗口，按 0.05 规则留下 {m0['n']} 个（{m0['val']['streams']} 条流、{m0['val']['videos']} 个源视频；比训练中监控用的那份大）。“近邻换” = 换成别的源视频里 WeMM 向量最相近、且与句子不符的一段（平均向量余弦 {m0['val']['near_vcos_mean']:.2f}）；“随机换” = 别的源视频的随机一段。逐个读。作业 {m0['job']}，{m0['gpu']}。"); P('')
    P('| LoRA | 换法 | 全部 | 窗口 5–20 段 | 21–35 段 | 36–51 段 | LL_真 − LL_换 的中位数（全部） |'); P('|---|---|---|---|---|---|---|')
    for n in NFV:
        Q = list(FV[n][0].values())
        for key, kn in (('near', '近邻换'), ('rand', '随机换')):
            cell = lambda qs: (f"{np.mean([q['ll']['true'] > q['ll'][key] for q in qs]):.3f}（{len(qs)}）" if qs else '–')
            P(f"| {LNF[n]} | {kn} | {cell(Q)} | {cell([q for q in Q if q['n'] <= 20])} | {cell([q for q in Q if 21 <= q['n'] <= 35])} | {cell([q for q in Q if q['n'] >= 36])} | {np.median([q['ll']['true'] - q['ll'][key] for q in Q]):+.2f} |")
    P('')
# ---------------- 4 full system
QF_, VF = rows(f'{R}/full/*.jsonl')
if QF_:
    ids = sorted(QF_, key=int); vids = sorted(set(QF_[i]['video'] for i in ids)); cl = [vids.index(QF_[i]['video']) for i in ids]; bt = Boot(cl); WSN = [w for w in ('N', 'Nb', 'O') if f'g0.2:{w}:own@o0' in QF_[ids[0]]['lg']]
    D152 = np.array([int(int(np.argmax(DS[i]['lg']['r0@o0'])) != DS[i]['gt']) for i in ids]); D131 = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 'r0', True) for i in ids]); tk = np.array([QF_[i]['task'] for i in ids])
    P(f"## 4 完整系统（LVBench {len(ids)} 题；细节库 8K + 片段区，片段从视频流状态写入，合并成 {min(v['G'] for v in VF)}–{max(v['G'] for v in VF)} 组；片段区单独 softmax × 固定门 0.2）"); P('')
    P(f"作业 {'、'.join(sorted(set(v['job'] for v in VF)))}；GPU {'、'.join(sorted(set(v['gpu'].replace('NVIDIA ', '') for v in VF)))}。两套（或三套）LoRA 在同一次视频流里写出，投影层都是 B2。区间按 20 个视频。"); P('')
    for avg, title in ((False, '原选项顺序（主数）'), (True, '四种选项顺序分数相加')):
        X = {w: np.array([right(QF_[i]['lg'], QF_[i]['gt'], w, avg) for i in ids]) for w in ['r0', 'masked_none'] + [f'{p}{w}:{s}' for p in ('g0.2:', 'masked_') for w in WSN for s in ('own', 'other')]}; r0 = X['r0']
        P(f'### {title}'); P(''); P(f"只用细节库：{r0.sum()} / {len(ids)}。"); P('')
        P('| LoRA | 本视频 | 别的视频 | 本 − 只用细节库 | 别 − 只用细节库 | 本 − 别 | 本对别错 / 本错别对 | 152 题：本 / 别 | 131 题：本 / 别 |'); P('|---|---|---|---|---|---|---|---|---|')
        for w in WSN:
            a, b = X[f'g0.2:{w}:own'], X[f'g0.2:{w}:other']; EST[('F', avg, w)] = (bt(a - r0), bt(a - b))
            P(f"| {LN[w]} | {a.sum()} | {b.sum()} | {f3(bt(a - r0))} | {f3(bt(b - r0))} | {f3(bt(a - b))} | {int(((a == 1) & (b == 0)).sum())} / {int(((a == 0) & (b == 1)).sum())} | {int((a * D152).sum())} / {int((b * D152).sum())} | {int((a * D131).sum())} / {int((b * D131).sum())} |")
        P('')
        for w in [w for w in WSN if w != 'O']:
            a, b, a2, b2 = X[f'g0.2:{w}:own'], X[f'g0.2:{w}:other'], X['g0.2:O:own'], X['g0.2:O:other']; EST[('F', avg, w, 'vs')] = bt((a - b) - (a2 - b2))
            P(f"{LN[w]} 减 {LN['O']}：本视频 {f3(bt(a - a2))}；别的视频 {f3(bt(b - b2))}；（本 − 别）{f3(bt((a - b) - (a2 - b2)))}；152 题上（本 − 别）{f3(bt((a - b) - (a2 - b2), D152))}。")
        P(''); mn = X['masked_none']; P(f'诊断：遮掉细节库，片段区与其余内容在同一个 softmax 里（不放片段 {mn.sum()}）：' + '；'.join(f"{LN[w]} 本 / 别 {X[f'masked_{w}:own'].sum()} / {X[f'masked_{w}:other'].sum()}（本 − 别 {f3(bt(X[f'masked_{w}:own'] - X[f'masked_{w}:other']))}）" for w in WSN) + '。'); P('')
        if not avg:
            P('按题型（答对题数；本 / 别）：'); P(''); P('| 题型 | 题数 | 只用细节库 | ' + ' | '.join(LN[w] for w in WSN) + ' |'); P('|---|---|---|' + '---|' * len(WSN))
            for t in sorted(set(tk)): k = tk == t; P(f"| {t} | {int(k.sum())} | {int(r0[k].sum())} | " + ' | '.join(f"{int(X[f'g0.2:{w}:own'][k].sum())} / {int(X[f'g0.2:{w}:other'][k].sum())}" for w in WSN) + ' |')
            P('')
    sm = [v['smoke'] for v in VF if v.get('smoke')]; P(f"核对：每个作业第一个视频，片段区长度为 0 时读数与只用细节库逐位相同 {'、'.join(s['empty_section_equals_r0'] for s in sm)}；换 LoRA 后模型里的张量与文件的最大差 {max(max(v_ for k_, v_ in s.items() if k_.startswith('lora_swap')) for s in sm)}。旧 LoRA 这一行与 ovo-127 / 128 是同一套权重和设置：原顺序 本 / 别，ovo-127 185 / 179，ovo-128 186 / 181，本次 {EST and int(np.array([right(QF_[i]['lg'], QF_[i]['gt'], 'g0.2:O:own', False) for i in ids]).sum())} / {int(np.array([right(QF_[i]['lg'], QF_[i]['gt'], 'g0.2:O:other', False) for i in ids]).sum())}；只用细节库 154、160，本次 {int(np.array([right(QF_[i]['lg'], QF_[i]['gt'], 'r0', False) for i in ids]).sum())}。"); P('')
    T = {k: sum(v['sec'].get(k, 0) for v in VF) for k in ('stream', 'reads_full', 'reads_masked')}; P(f"用时（各视频相加）：视频流 {T['stream']:.0f} 秒，完整系统读数 {T['reads_full']:.0f} 秒，遮掉细节库的读数 {T['reads_masked']:.0f} 秒，合计 {sum(v['total'] for v in VF):.0f} 秒。"); P('')
# ---------------- 5 evidence-only single segment
NE = [n for n in ('new', 'best', 'old') if os.path.exists(f'{R}/eval/{n}_ev_lvb.jsonl')]
if NE:
    P('## 5 只给证据段的单段读法（ovo-126 的设置：证据段写在最前，问题紧跟其后）'); P('')
    QS = {n: rows(f'{R}/eval/{n}_ev_lvb.jsonl')[0] for n in NE}; ids = sorted(QS[NE[0]], key=int); vids = sorted(set(QS[NE[0]][i]['video'] for i in ids)); cl = [vids.index(QS[NE[0]][i]['video']) for i in ids]; D152 = np.array([int(int(np.argmax(DS[i]['lg']['r0@o0'])) != DS[i]['gt']) for i in ids])
    P(f'### LVBench {len(ids)} 题'); P(''); table(QS, NE, 'own', 'other', 'none', cl, ids, EST, 'E', D152); P('（ovo-126 当时的评测：只给问题 86，本 110，别 86，原选项顺序。）'); P('')
    if all(os.path.exists(f'{R}/eval/{n}_ev_val.jsonl') for n in NE):
        QS = {n: rows(f'{R}/eval/{n}_ev_val.jsonl')[0] for n in NE}; ids = sorted(QS[NE[0]]); stems = sorted(set(QS[NE[0]][i]['stem'] for i in ids)); cl = [stems.index(QS[NE[0]][i]['stem']) for i in ids]
        P(f'### 验证 {len(ids)} 题'); P(''); table(QS, NE, 'own', 'other', 'none', cl, ids, EST, 'EV'); P('（ovo-126 当时：只给问题 116，本 172，别 138，原选项顺序。）'); P('')
# ---------------- 6 smoke checks
if os.path.exists(f'{R}/smoke_checks.json'):
    C = json.load(open(f'{R}/smoke_checks.json')); P('## 6 冒烟时的核对'); P('')
    a = C['sentence_LL_batched_vs_single_per_token_absdiff']; b = C['qa_letters_batched_vs_single']
    P(f"- 训练用的成批读法（片段区右侧补齐并遮掉）与逐个读的参照读法，同一套权重：句子每词对数似然之差 平均 {a['mean']}、最大 {a['max']}（{a['n']} 次读）；问答字母分数最大差 {b['max_diff']}，选的选项不同 {b['choice_differs']} / {b['reads']}。")
    P(f"- “换”的窗口与原窗口只在被换的槽位不同：实际不同的槽位 {C['swap_slots_changed']}，应为 {C['swap_slot_expected']}。"); P(f"- 冒烟作业 {C['job']}，{C['gpu']}；LoRA 的 B 在几次更新后最大绝对值 {C['loraB_absmax_after_updates']:.5f}（确认在更新）；显存峰值 {C['gb_peak']} GB。"); P('')
# ---------------- 7 frozen reading
if ('F', False, 'N') in EST and ('M', False, 'new') in EST:
    P('## 7 事先写定的读法（sha d2340f8779e8）'); P('')
    fN, fO = EST[('F', False, 'N')][1], EST[('F', False, 'O')][1]; mN, mO = EST[('M', False, 'new')][1], EST[('M', False, 'old')][1]; uN, uO = (EST.get(('U', False, 'new')) or (None, None))[1], (EST.get(('U', False, 'old')) or (None, None))[1]
    P(f"- 完整系统（门 0.2，原选项顺序）本 − 别：新 {f3(fN)}，旧 {f3(fO)}；新减旧 {f3(EST[('F', False, 'N', 'vs')])}。")
    P(f"- 多段无细节库（原选项顺序）本 − 别：合并成 51 组 新 {f3(mN)}，旧 {f3(mO)}" + (f"；前 51 段不合并 新 {f3(uN)}，旧 {f3(uO)}" if uN else '') + '。')
    c1 = fN[0] >= 10 and fN[1] > 0; c2 = mN[0] > mO[0]; c3 = fN[0] > fO[0]
    P(f"- 门槛：完整系统 本 − 别 ≥ +10 且区间下端高于 0 → {'满足' if c1 else '不满足'}；多段无细节库（合并成 51 组）新高于旧 → {'是' if c2 else '否'}；完整系统新高于旧 → {'是' if c3 else '否'}。标签：**{'有用' if c1 and c2 else '部分' if c2 and c3 else '否'}**。"); P('')
open(f'{R}/an129_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
