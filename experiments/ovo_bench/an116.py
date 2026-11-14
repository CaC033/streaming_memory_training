"""ovo-116 summary tables. Validation (results/r116/val): one copy per question id (209; the copy from the stream whose target is the
question's video, else the first), 95% bootstrap over the question's video (5,000 multinomial). LVBench (results/r116/lvb): 314 questions,
bootstrap over the 20 videos. Order-averaged score: each original option's score averaged over the cyclic orders mcq(x, k) (m112 path).
Hard questions = question only wrong and the no-segment read of the same condition wrong. LVBench letter debiasing = rr_debias4.py:
leave-one-video-out mean letter shift, 'a' = the read minus its LOO mean centred shift relative to the matching no-segment read, 'b' = every
read (no-segment included) minus its own LOO mean centred letter scores. Evidence multiple = evidence-group share of the segment-path
attention (last prompt token) / (evidence groups / groups), averaged over questions, then |g|-weighted over the 48 heads."""
import json, glob, os, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R5 = f'{B}/results/r116'; VALD = os.environ.get('AN116_VAL', 'val'); OUT = f"{R5}/{os.environ.get('AN116_OUT', 'an116_out.md')}"
L = []; P = L.append; FULL = [3, 7, 11, 15, 19, 23]
def bootf(cl, NS, seed):
    W = np.random.default_rng(seed).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v, m=None):
        v = np.asarray(v, float) * (1 if m is None else np.asarray(m, float)); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
    return est
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
# ---------------- training log
LOG = [json.loads(l) for l in open(f'{R5}/train/log.jsonl')]
P('# ovo-116 汇总'); P('')
P(f"- 训练 {len(LOG)} 次更新（每次两臂各一步）；GPU：{sorted(set(r['gpu'].replace('NVIDIA ', '') for r in LOG))}；作业 {sorted(set(r['job'] for r in LOG))}；每次更新平均 {np.mean([r['sec_total'] for r in LOG]):.0f} 秒（两条流 {np.mean([r['sec_streams'] for r in LOG]):.0f} 秒，臂 A {np.mean([r['armA']['sec_update'] for r in LOG]):.0f} 秒，臂 B {np.mean([r['armB']['sec_update'] for r in LOG]):.0f} 秒）")
for X in ('A', 'B'):
    q = [r[f'arm{X}'] for r in LOG]
    P(f"- 臂 {X}：问答损失 第 1–10 次平均 {np.mean([x['loss_qa'] for x in q[:10]]):.3f} → 第 {len(q) - 9}–{len(q)} 次 {np.mean([x['loss_qa'] for x in q[-10:]]):.3f}；对照损失 {np.mean([x['loss_contrast_nv'] for x in q[:10] if x['loss_contrast_nv'] is not None]):.3f} → {np.mean([x['loss_contrast_nv'] for x in q[-10:] if x['loss_contrast_nv'] is not None]):.3f}（log2 = 0.693）；第 {len(q)} 次各层门绝对值最大 {q[-1]['gate_absmax_per_layer']}；LoRA B 范数 {q[-1]['lora_B_norm']:.4f}")
if os.path.exists(f'{R5}/train/end_check.json'): P(f"- 训练结束检查：{json.load(open(f'{R5}/train/end_check.json'))}")
P('')
# ---------------- validation
rows = [json.loads(l) for f in sorted(glob.glob(f'{R5}/{VALD}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; SR = [r for r in rows if r['kind'] == 'stream']
by = collections.defaultdict(list)
for r in Q: by[r['id']].append(r)
V = [next((r for r in by[i] if r['is_target'] == 1), by[i][0]) for i in sorted(by)]
stems = sorted(set(r['stem'] for r in V)); cl = np.array([stems.index(r['stem']) for r in V]); est = bootf(cl, len(stems), 115)
G = {nm: np.abs(np.array(g)) for nm, g in SR[0]['gates'].items()}
P(f"## 验证（{len(Q)} 行 → 去重 {len(V)} 题，{len(stems)} 个视频聚类；GPU {sorted(set(s['gpu'].replace('NVIDIA ', '') for s in SR))}）"); P('')
CHK = {json.dumps(s['checks'], sort_keys=True) for s in SR}; P('- 冒烟：' + '；'.join(CHK)); P('')
def right(k): return np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in V])
def oavg(k_of):
    out = []
    for r in V:
        n = r['n_opt']; S = np.zeros(n)
        for kk in range(n): sc = np.array(r['lg'][k_of(kk)], float); S += sc[[(j - kk) % n for j in range(n)]]
        out.append(float(np.argmax(S) == r['gt']))
    return np.array(out)
qo = right('qonly'); CK = [c for c in ('A25', 'B25', 'A50', 'B50') if f'{c}:own_2048' in V[0]['lg']]
CONDS = [('2048', '', '2K 不删'), ('2048', 'del_', '2K 删证据段细节'), ('8192', '', '8K 不删')]
for bud, pre, nm in CONDS:
    rn = right(f'{pre}none_{bud}'); hard = (qo == 0) & (rn == 0)
    P(f'### 验证 {nm}，原选项顺序（不读片段 {int(rn.sum())}；难题 {int(hard.sum())} 题 = 只给问题答错且不读片段也答错）'); P('')
    P('| 检查点 | 读本视频 | 读别的视频 | 平均段 | 本视频 − 别的视频 | 本视频 − 不读 | 平均段 − 不读 | 不读对读了错 / 读了才对 | 难题：本视频 / 别的视频 |'); P('|---|---|---|---|---|---|---|---|---|')
    rows_ = [(c, c) for c in CK] + ([('R50', 'ovo-111 第 50 步（同卡参照）')] if pre == '' and bud == '2048' else [])
    for c, lab in rows_:
        ro, rx = right(f'{c}:{pre}own_{bud}'), right(f'{c}:{pre}other_{bud}'); rm = right(f'{c}:{pre}mean_{bud}') if f'{c}:{pre}mean_{bud}' in V[0]['lg'] else None
        P(f"| {lab} | {int(ro.sum())} | {int(rx.sum())} | {int(rm.sum()) if rm is not None else '—'} | {f3(est(ro - rx))} | {f3(est(ro - rn))} | {f3(est(rm - rn)) if rm is not None else '—'} | {int(((rn == 1) & (ro == 0)).sum())} / {int(((rn == 0) & (ro == 1)).sum())} | {int(ro[hard].sum())} / {int(rx[hard].sum())} |")
    P('')
MAIN = {}
MCK = [c for c in ('A50', 'B50') if f'{c}:own_2048' in V[0]['lg']] or [c for c in ('A25', 'B25') if f'{c}:own_2048' in V[0]['lg']]
P(f'### 主比较：验证 2K 不删，选项循环顺序取平均分后计分（{"、".join(MCK)}）'); P('')
P('| 读法 | 答对 | − 不读 | 不读对读了错 / 读了才对 |'); P('|---|---|---|---|')
an = oavg(lambda kk: 'none_2048' if kk == 0 else f'none@o{kk}_2048'); P(f'| 不读片段 | {int(an.sum())} | — | — |')
for c in MCK:
    R_ = {k: oavg(lambda kk, k=k: f'{c}:{k}_2048' if kk == 0 else f'{c}:{k}@o{kk}_2048') for k in ('own', 'other', 'mean')}; MAIN[c] = R_
    for k, lab in (('own', '读本视频'), ('other', '读别的视频'), ('mean', '平均段')): P(f"| 臂 {c[0]} {lab} | {int(R_[k].sum())} | {f3(est(R_[k] - an))} | {int(((an == 1) & (R_[k] == 0)).sum())} / {int(((an == 0) & (R_[k] == 1)).sum())} |")
P('')
for c in MAIN:
    d = est(MAIN[c]['own'] - MAIN[c]['other']); hard = (qo == 0) & (an == 0)
    P(f"- 臂 {c[0]}：读本视频 − 读别的视频 {f3(d)}；读本视频 − 平均段 {f3(est(MAIN[c]['own'] - MAIN[c]['mean']))}；难题（换序平均下不读也错，{int(hard.sum())} 题）本视频 − 别的视频 {f3(est(MAIN[c]['own'] - MAIN[c]['other'], hard))}")
    MAIN[c]['d'] = d; MAIN[c]['own_minus_none'] = est(MAIN[c]['own'] - an)
if 'A50' in MAIN and 'B50' in MAIN:
    dd = (MAIN['B50']['own'] - MAIN['B50']['other']) - (MAIN['A50']['own'] - MAIN['A50']['other'])
    P(f"- 臂 B − 臂 A（同口径的 本视频 − 别的视频 之差）：{f3(est(dd))}；读本视频 臂 B − 臂 A {f3(est(MAIN['B50']['own'] - MAIN['A50']['own']))}")
P('')
OC = [('2048', 'del_', '2K 删证据段细节'), ('8192', '', '8K 不删'), ('2048', 'masked_', '遮掉细节库 2K')]
if MCK and f'{MCK[0]}:masked_own@o1_2048' in V[0]['lg']:
    P(f'### 补充（lead 2026-11-15 追加）：其余三种条件也按选项循环顺序取平均分后计分（{"、".join(MCK)}）'); P('')
    P('| 条件 | 不读 | 检查点 | 读本视频 | 读别的视频 | 平均段 | 本视频 − 别的视频 | 本视频 − 不读 | 平均段 − 不读 |'); P('|---|---|---|---|---|---|---|---|---|')
    for bud, pre, lab in OC:
        ok = lambda base, b=bud: (lambda kk: base if kk == 0 else base.replace(f'_{b}', f'@o{kk}_{b}'))
        an_ = oavg(ok(f'{pre}none_{bud}'))
        for c in MCK:
            R_ = {k: oavg(ok(f'{c}:{pre}{k}_{bud}')) for k in ('own', 'other', 'mean')}
            P(f"| {lab} | {int(an_.sum())} | {c} | {int(R_['own'].sum())} | {int(R_['other'].sum())} | {int(R_['mean'].sum())} | {f3(est(R_['own'] - R_['other']))} | {f3(est(R_['own'] - an_))} | {f3(est(R_['mean'] - an_))} |")
        if len(MCK) == 2:
            c1, c2 = MCK; d1 = oavg(ok(f'{c1}:{pre}own_{bud}')) - oavg(ok(f'{c1}:{pre}other_{bud}')); d2 = oavg(ok(f'{c2}:{pre}own_{bud}')) - oavg(ok(f'{c2}:{pre}other_{bud}'))
            P(f'| {lab} | | 臂 B − 臂 A（本视频 − 别的视频） | | | | {f3(est(d2 - d1))} | | |')
    P('')
P('### 遮掉细节库（验证 2K，原顺序）'); P('')
if os.environ.get('AN116_VALONLY'):
    P('| 检查点 | 不读 | 读本视频 | 读别的视频 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|'); mn = right('masked_none_2048')
    for c in CK: mo, mx = right(f'{c}:masked_own_2048'), right(f'{c}:masked_other_2048'); P(f'| {c} | {int(mn.sum())} | {int(mo.sum())} | {int(mx.sum())} | {f3(est(mo - mx))} |')
    open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); raise SystemExit(0)
P('| 检查点 | 不读 | 读本视频 | 读别的视频 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|')
mn = right('masked_none_2048')
for c in CK: mo, mx = right(f'{c}:masked_own_2048'), right(f'{c}:masked_other_2048'); P(f'| {c} | {int(mn.sum())} | {int(mo.sum())} | {int(mx.sum())} | {f3(est(mo - mx))} |')
P('')
P('### 读片段那一路的证据组注意力（验证 2K 不删，读本视频，最后一个提示 token）'); P('')
P('| 检查点 | 证据组份额 / 均匀值（48 头平均） | 按 abs(g) 加权 | 各层（头平均） | 最后一组份额（abs(g) 加权，均匀 ≈ 1/组数） |'); P('|---|---|---|---|---|')
for c in CK + ['R50']:
    A_ = [r['att'][c] for r in V if c in r['att']]
    if not A_: continue
    MU = np.array([[np.array(a[str(li)]['share']) / (a['n_ev'] / a['G']) for li in FULL] for a in A_]); LA = np.array([[a[str(li)]['last'] for li in FULL] for a in A_]); w = G[c] / G[c].sum() if G[c].sum() > 0 else np.ones_like(G[c]) / G[c].size
    P(f"| {c} | {MU.mean():.2f} | {(MU.mean(0) * w).sum():.2f} | {' / '.join(f'{x:.2f}' for x in MU.mean((0, 2)))} | {(LA.mean(0) * w).sum():.3f}（均匀 {np.mean([1 / a['G'] for a in A_]):.3f}） |")
P('')
# ---------------- LVBench
rows = [json.loads(l) for f in sorted(glob.glob(f'{R5}/lvb/*.jsonl')) for l in open(f)]; LQ = [r for r in rows if r['kind'] == 'q']; VR = [r for r in rows if r['kind'] == 'video']
if LQ:
    vids = sorted(set(r['video'] for r in LQ)); cll = np.array([vids.index(r['video']) for r in LQ]); estl = bootf(cll, len(vids), 1151)
    def rl(k, LG=None): return np.array([float(np.argmax((LG[i] if LG else r['lg'][k])) == r['gt']) for i, r in enumerate(LQ)])
    cen = lambda a: a - a.mean()
    def debias(rd, ref, mode):
        out = np.zeros(len(LQ))
        for u in vids:
            tr = [r for r in LQ if r['video'] != u]
            if mode == 'a' and ref is not None: shf = np.mean([cen(np.array(r['lg'][rd]) - np.array(r['lg'][ref])) for r in tr], 0)
            elif mode == 'b': shf = np.mean([cen(np.array(r['lg'][rd], float)) for r in tr], 0)
            else: shf = np.zeros(4)
            for i, r in enumerate(LQ):
                if r['video'] == u: out[i] = float(np.argmax(np.array(r['lg'][rd]) - shf) == r['gt'])
        return out
    P(f"## LVBench（{len(LQ)} 题，{len(vids)} 个视频；8K，片段区合并到最多 51 组，结尾提问；GPU {sorted(set(v['gpu'].replace('NVIDIA ', '') for v in VR))}）"); P('')
    P('- 冒烟：' + '；'.join(sorted({json.dumps(v['smoke'], sort_keys=True) for v in VR if v['smoke']})))
    cn = rl('carved_none'); P(f"- 只给问题 {int(rl('qonly').sum())}；划出片段预算、不读片段 {int(cn.sum())}；遮掉细节库不读 {int(rl('masked_none').sum())}"); P('')
    P('| 臂 | 去字母偏移 | 不读 | 读本视频 | 读别的视频 | 平均段 | 本视频 − 别的视频 | 本视频 − 不读 | 不读对读了错 / 读了才对 |'); P('|---|---|---|---|---|---|---|---|---|')
    LVM = {}
    for X in ('A', 'B'):
        for mode, ml in (('raw', '原始'), ('a', 'a（读法相对不读的偏移）'), ('b', 'b（各读法自己的偏移）')):
            n_ = debias('carved_none', None, mode); o_ = debias(f'{X}:own', 'carved_none', mode); x_ = debias(f'{X}:other', 'carved_none', mode); m_ = debias(f'{X}:mean', 'carved_none', mode)
            LVM[(X, mode)] = est_ = estl(o_ - x_)
            P(f"| {X} | {ml} | {int(n_.sum())} | {int(o_.sum())} | {int(x_.sum())} | {int(m_.sum())} | {f3(est_)} | {f3(estl(o_ - n_))} | {int(((n_ == 1) & (o_ == 0)).sum())} / {int(((n_ == 0) & (o_ == 1)).sum())} |")
    dd = (rl('B:own') - rl('B:other')) - (rl('A:own') - rl('A:other')); P(f'- 臂 B − 臂 A（本视频 − 别的视频之差，原始）：{f3(estl(dd))}'); P('')
    mn = rl('masked_none'); P('| 臂 | 遮细节库：不读 / 读本视频 / 读别的视频 | 本视频 − 别的视频 |'); P('|---|---|---|')
    for X in ('A', 'B'): mo, mx = rl(f'{X}:masked_own'), rl(f'{X}:masked_other'); P(f'| {X} | {int(mn.sum())} / {int(mo.sum())} / {int(mx.sum())} | {f3(estl(mo - mx))} |')
    QEV = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
    for X in ('A', 'B'):
        mus = []; lasts = []; gw = None
        for f in sorted(glob.glob(f'{R5}/lvb/*.{X}.att.npz')):
            z = np.load(f); tl = z['tiles']; gf, gl = z['groups_first'], z['groups_last']; Gn = len(gf); gw = np.abs(z['gates'])
            for i, q in enumerate(z['qids']):
                x = QEV[int(q)]; ea, eb = float(x['ev_a']), float(x['ev_b']); hit = (tl[:, 0] <= eb) & (tl[:, 1] > ea)
                if not hit.any(): hit = np.zeros(len(tl), bool); hit[int(np.argmin(np.abs(tl.mean(1) - (ea + eb) / 2)))] = True
                eg = np.array([hit[gf[g]:gl[g] + 1].any() for g in range(Gn)]); a = z['grp_own'][i]; mus.append(a[..., eg].sum(-1) / (eg.sum() / Gn)); lasts.append(a[..., -1])
        if mus:
            MU = np.mean(mus, 0); w = gw / gw.sum() if gw.sum() > 0 else np.ones_like(gw) / gw.size
            P(f"- 臂 {X} LVBench 读本视频证据组倍数：48 头平均 {MU.mean():.2f}，abs(g) 加权 {(MU * w).sum():.2f}；最后一组份额（abs(g) 加权）{(np.mean(lasts, 0) * w).sum():.3f}")
    P('')
# ---------------- verdict
P('## 冻结标准判定'); P('')
for c in MAIN:
    d = MAIN[c]['d'][0]; on = MAIN[c]['own_minus_none'][0]
    v_ = '成立' if (d >= 8 and on >= 0) else ('线索' if d >= 4 else '不成立')
    P(f"- 臂 {c[0]}：验证 2K 不删、4 种顺序平均 读本视频 − 读别的视频 {d:+.0f}，读本视频 − 不读 {on:+.0f} → **{v_}**" + (f"；LVBench 原始 {LVM[(c[0], 'raw')][0]:+.0f}、去偏移 a {LVM[(c[0], 'a')][0]:+.0f}、b {LVM[(c[0], 'b')][0]:+.0f}（≥ 8 记为 LVBench 上也成立）" if LQ else ''))
P(''); P(f"- 读写时间合计（不含模型加载）：验证 {sum(s['total'] for s in SR) / 3600:.2f} 小时" + (f"，LVBench {sum(v['total'] for v in VR) / 3600:.2f} 小时" if LQ else ''))
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
