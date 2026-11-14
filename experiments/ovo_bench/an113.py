"""ovo-113 summary tables (results/r113/val/<target>.jsonl from m113v.py, results/r113/lvb/<video>.jsonl from m113e.py) and the frozen
first-test verdicts. Validation: one copy per question id (209; the copy from the stream whose target is the question's video, else the first),
95% bootstrap over the question's video (5,000 multinomial). LVBench: 314 questions, bootstrap over the 20 videos. Hard questions = question
only wrong and the no-segment read of the same condition wrong. Frozen judgments use the validation 2K kept condition (the condition of the
checkers' reference numbers); 2K deleted and 8K kept are reported next to it. tau (card 3) is chosen on validation 2K kept only (most right
answers of c3own, ties -> smaller tau); the late-fusion weight lambda likewise (none + lambda * per-option max cosine)."""
import json, glob, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R3 = f'{B}/results/r113'; OUT = f'{R3}/an113_out.md'
L = []; P = L.append
def boot_fn(cl, NS, seed):
    W = np.random.default_rng(seed).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v, m=None):
        v = np.asarray(v, float) * (1 if m is None else np.asarray(m, float)); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
    return est
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
# ---------------- validation
rows = [json.loads(l) for f in sorted(glob.glob(f'{R3}/val/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; SR = [r for r in rows if r['kind'] == 'stream']
by = collections.defaultdict(list)
for r in Q: by[r['id']].append(r)
V = [next((r for r in by[i] if r['is_target'] == 1), by[i][0]) for i in sorted(by)]
stems = sorted(set(r['stem'] for r in V)); clv = np.array([stems.index(r['stem']) for r in V]); estv = boot_fn(clv, len(stems), 113)
TAUS = SR[0]['taus']
def rv(k, R=None): return np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in (R or V)])
qo = rv('qonly')
P(f'# ovo-113 汇总'); P('')
P(f'- 验证：{len(Q)} 行 → 去重 {len(V)} 题，{len(stems)} 个视频聚类，{len(SR)} 条流；GPU ' + '，'.join(sorted(set(s['gpu'].replace('NVIDIA ', '') for s in SR))))
CHK = {json.dumps(s['checks'], sort_keys=True) for s in SR}; P(f'- 验证冒烟（每个作业第一条流）{len(CHK)} 种结果：'); [P(f'  - {c}') for c in CHK]
P(f"- 软 token 每维均方根（第一条流）：{SR[0].get('soft_rms') or [s.get('soft_rms') for s in SR if s.get('soft_rms')][0]}"); P('')
CONDS = [('2048', '', '2K 不删'), ('2048', 'del_', '2K 删证据段细节'), ('8192', '', '8K 不删')]
ARMS = [('', 'ovo-111 原映射（参照）'), ('_or', '卡 2 正交词映射'), ('_rg', '卡 2 最小二乘词映射'), ('_c5', '卡 5 读出端减本流组平均（ovo-111 原映射）')]
RES = {}
for bud, pre, nm in CONDS:
    rn = rv(f'{pre}none_{bud}'); hard = (qo == 0) & (rn == 0)
    P(f'## 验证 {nm}（209 题；不读片段 {int(rn.sum())}；难题 {int(hard.sum())} 题 = 只给问题答错且不读片段也答错）'); P('')
    P('| 读法组 | 读本视频 | 读别的视频 | 平均段 | 本视频 − 别的视频 | 本视频 − 不读 | 平均段 − 不读 | 难题：本视频 / 别的视频 | 难题：本视频 − 别的视频 |'); P('|---|---|---|---|---|---|---|---|---|')
    for a, lab in ARMS:
        ro, rx, rm = rv(f'{pre}own{a}_{bud}'), rv(f'{pre}other{a}_{bud}'), rv(f'{pre}mean{a}_{bud}')
        RES[('val', bud, pre, a)] = dict(own=ro.sum(), other=rx.sum(), mean=rm.sum(), none=rn.sum(), d=estv(ro - rx), dn=estv(ro - rn))
        P(f'| {lab} | {int(ro.sum())} | {int(rx.sum())} | {int(rm.sum())} | {f3(estv(ro - rx))} | {f3(estv(ro - rn))} | {f3(estv(rm - rn))} | {int(ro[hard].sum())} / {int(rx[hard].sum())} | {f3(estv(ro - rx, hard))} |')
    P('')
# card 3 step 1 (validation, detail store masked, 2K)
mn, mo, mx, eo, ex = (rv(k) for k in ('masked_none_2048', 'masked_own_2048', 'masked_other_2048', 'masked_evown_2048', 'masked_evoth_2048'))
P('## 卡 3 第一步（验证 209 题，2K，遮掉细节库 = 只留前缀和最近窗口）'); P('')
P('| 读法 | 答对 | − 不读片段（遮细节库） |'); P('|---|---|---|')
for lab, x in (('不读片段（遮细节库）', mn), ('读本视频全部片段', mo), ('读别的视频全部片段', mx), ('只读真证据组：本视频', eo), ('只读真证据组：别的视频同槽位', ex)): P(f'| {lab} | {int(x.sum())} | {f3(estv(x - mn)) if lab != "不读片段（遮细节库）" else "—"} |')
P(f'- 只读真证据组 本视频 − 别的视频：{f3(estv(eo - ex))}；全部片段 本视频 − 别的视频：{f3(estv(mo - mx))}'); P('')
RES['c3s1_val'] = estv(eo - ex)
# card 3 step 2 (validation)
P('## 卡 3 第二步（验证 209 题）：段区注意力换成 softmax(原始 WeMM 余弦(选项, 组) / τ)'); P('')
P('| 条件 | τ | 读本视频 | 读别的视频 | 打乱顺序 | 本视频 − 别的视频 | 本视频 − 打乱 | 本视频 − 不读 |'); P('|---|---|---|---|---|---|---|---|')
for bud, pre, nm in CONDS:
    rn = rv(f'{pre}none_{bud}')
    for tau in TAUS:
        ro, rx, rs = (rv(f'{pre}{k}_{tau}_{bud}') for k in ('c3own', 'c3oth', 'c3shuf'))
        P(f'| {nm} | {tau} | {int(ro.sum())} | {int(rx.sum())} | {int(rs.sum())} | {f3(estv(ro - rx))} | {f3(estv(ro - rs))} | {f3(estv(ro - rn))} |')
sc = [(rv(f'c3own_{tau}_2048').sum(), -tau) for tau in TAUS]; TAU = -max(sc)[1]
P(f'- 在验证 2K 不删上选 τ（读本视频答对最多，平手取小）：τ = {TAU}'); P('')
# late fusion (validation selects lambda)
LAMS = [0, 1, 2, 5, 10, 20, 50, 100]
def lf_right(R, base_key, lfk, lam): return np.array([float(np.argmax(np.array(r['lg'][base_key]) + lam * np.array(r['lf'][lfk])) == r['gt']) for r in R])
lv = [(lf_right(V, 'none_2048', 'own', l).sum(), -l) for l in LAMS]; LAM = -max(lv)[1]
P(f"- 晚融合（不读分数 + λ × 各选项与所有段的最大原始余弦），验证 2K 不删：" + '，'.join(f'λ={l} {int(lf_right(V, "none_2048", "own", l).sum())}' for l in LAMS) + f'；选 λ = {LAM}（别的视频段 {int(lf_right(V, "none_2048", "oth", LAM).sum())}）'); P('')
# ---------------- LVBench
rows = [json.loads(l) for f in sorted(glob.glob(f'{R3}/lvb/*.jsonl')) for l in open(f)]; LQ = [r for r in rows if r['kind'] == 'q']; VR = [r for r in rows if r['kind'] == 'video']
vids = sorted(set(r['video'] for r in LQ)); cll = np.array([vids.index(r['video']) for r in LQ]); estl = boot_fn(cll, len(vids), 1131)
SETS = json.load(open(f'{R3}/sets.json')); k43 = np.array([r['id'] in set(SETS['KEY43']) for r in LQ])
def rl(k): return np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in LQ])
P(f'## LVBench（{len(LQ)} 题，{len(vids)} 个视频；8K 细节库，片段区合并到最多 51 组，结尾提问）'); P('')
P('- GPU ' + '，'.join(sorted(set(v['gpu'].replace('NVIDIA ', '') for v in VR))) + f"；每个视频平均 {np.mean([v['total'] for v in VR]):.0f} 秒")
LCHK = [v['smoke'] for v in VR if v['smoke']]; P(f'- LVBench 冒烟（每个作业第一个视频）：'); [P(f'  - {json.dumps(c, sort_keys=True)}') for c in LCHK]
cn = rl('carved_none'); P(f"- 只给问题 {int(rl('qonly').sum())}；划出片段预算、不读片段 {int(cn.sum())}；遮掉细节库不读 {int(rl('masked_none').sum())}"); P('')
P('| 读法组 | 读本视频 | 读别的视频 | 平均段 | 本视频 − 别的视频 | 本视频 − 不读 | 平均段 − 不读 | 43 题：本视频 / 别的视频 / 不读 |'); P('|---|---|---|---|---|---|---|---|')
for a, lab in ARMS:
    ro, rx, rm = rl(f'own{a}'), rl(f'other{a}'), rl(f'mean{a}')
    RES[('lvb', a)] = dict(own=ro.sum(), other=rx.sum(), mean=rm.sum(), none=cn.sum(), d=estl(ro - rx), dn=estl(ro - cn))
    P(f'| {lab} | {int(ro.sum())} | {int(rx.sum())} | {int(rm.sum())} | {f3(estl(ro - rx))} | {f3(estl(ro - cn))} | {f3(estl(rm - cn))} | {int(ro[k43].sum())} / {int(rx[k43].sum())} / {int(cn[k43].sum())} |')
P('')
mn, mo, mx, eo, ex = (rl(k) for k in ('masked_none', 'masked_own', 'masked_other', 'masked_evown', 'masked_evoth'))
P('### 卡 3 第一步（LVBench，遮掉细节库）'); P('')
P('| 读法 | 314 题 | 43 题 |'); P('|---|---|---|')
for lab, x in (('不读片段（遮细节库）', mn), ('读本视频全部片段', mo), ('读别的视频全部片段', mx), ('只读真证据组：本视频', eo), ('只读真证据组：别的视频同槽位', ex)): P(f'| {lab} | {int(x.sum())} | {int(x[k43].sum())} |')
P(f'- 只读真证据组 本视频 − 别的视频：314 题 {f3(estl(eo - ex))}；43 题 {f3(estl(eo - ex, k43))}；每题证据组平均 {np.mean([len(r["evg"]) for r in LQ]):.1f} 个'); P('')
RES['c3s1_lvb43'] = estl(eo - ex, k43)
P(f'### 卡 3 第二步（LVBench；τ 由验证集选定 = {TAU}，其余 τ 只作参考）'); P('')
P('| τ | 读本视频 | 读别的视频 | 打乱顺序 | 本视频 − 别的视频 | 本视频 − 打乱 | 本视频 − 不读 | 43 题：本视频 / 别的视频 |'); P('|---|---|---|---|---|---|---|---|')
for tau in TAUS:
    ro, rx, rs = (rl(f'{k}_{tau}') for k in ('c3own', 'c3oth', 'c3shuf'))
    if tau == TAU: RES['c3s2'] = dict(own=ro.sum(), other=rx.sum(), d=estl(ro - rx), dn=estl(ro - cn))
    P(f"| {tau}{'（选定）' if tau == TAU else ''} | {int(ro.sum())} | {int(rx.sum())} | {int(rs.sum())} | {f3(estl(ro - rx))} | {f3(estl(ro - rs))} | {f3(estl(ro - cn))} | {int(ro[k43].sum())} / {int(rx[k43].sum())} |")
for lfk, nm in (('own30', '所有 30 秒段'), ('owng', '合并后的组')):
    lo_ = np.array([float(np.argmax(np.array(r['lg']['carved_none']) + LAM * np.array(r['lf'][lfk])) == r['gt']) for r in LQ]); lx_ = np.array([float(np.argmax(np.array(r['lg']['carved_none']) + LAM * np.array(r['lf'][lfk.replace('own', 'oth')])) == r['gt']) for r in LQ])
    P(f'- 晚融合一臂（λ = {LAM} 由验证集选定；{nm}取最大余弦）：本视频 {int(lo_.sum())}，别的视频 {int(lx_.sum())}，本视频 − 别的视频 {f3(estl(lo_ - lx_))}，本视频 − 不读 {f3(estl(lo_ - cn))}；43 题 {int(lo_[k43].sum())} / {int(lx_[k43].sum())}')
P('')
# ---------------- frozen verdicts
P('## 冻结标准判定（验证集用 2K 不删）'); P('')
for a, lab in (('_or', '卡 2 正交词映射'), ('_rg', '卡 2 最小二乘词映射')):
    dv = RES[('val', '2048', '', a)]['d'][0]; dl = RES[('lvb', a)]['d'][0]; fl = RES[('lvb', a)]['own'] < RES[('lvb', a)]['none']
    P(f"- {lab}：验证 本视频 − 别的视频 {dv:+.0f}（淘汰线 < 4），LVBench {dl:+.0f}（< 5）→ {'淘汰' if (dv < 4 and dl < 5) else '不淘汰'}；底线 LVBench 读本视频 {int(RES[('lvb', a)]['own'])} 对不读 {int(RES[('lvb', a)]['none'])} → {'触发（淘汰）' if fl else '未触发'}")
r5 = RES[('val', '2048', '', '_c5')]; dv = r5['d'][0]; dn = r5['dn'][0]
P(f"- 卡 5：验证 本视频 − 别的视频 {dv:+.0f}（淘汰线 < 5），本视频 − 不读 {dn:+.0f}（低于不读 3 题以上即淘汰）→ {'淘汰' if (dv < 5 or dn < -3) else '不淘汰'}")
d1 = RES['c3s1_val'][0]; P(f"- 卡 3 第一步：验证 只读真证据组 本视频 − 别的视频 {d1:+.0f}（停线 < 3）→ {'停（按用户要求第二步照做）' if d1 < 3 else '通过'}；LVBench 43 题 {RES['c3s1_lvb43'][0]:+.0f}")
c = RES['c3s2']; P(f"- 卡 3 第二步（τ = {TAU}）：LVBench 本视频 − 别的视频 {c['d'][0]:+.0f}（淘汰线 < 10）→ {'淘汰' if c['d'][0] < 10 else '不淘汰'}；底线 LVBench 读本视频 {int(c['own'])} 对不读 {int(cn.sum())} → {'触发（淘汰）' if c['own'] < cn.sum() else '未触发'}")
P(''); P(f"- GPU 时间（只计每条流 / 每个视频的读写时间，不含模型加载）：验证 {sum(s['total'] for s in SR) / 3600:.2f} 小时，LVBench {sum(v['total'] for v in VR) / 3600:.2f} 小时")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
