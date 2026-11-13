"""ovo-110 analysis -> results/r110/an110_out.md (an107.py with the comparison run = ovo-107 and LoRA columns): training log summary, validation table (10 validation videos), LVBench 314 reads (same job per
video, m104e.py with the selected checkpoint). Paired differences: 95% bootstrap over the 20 LVBench videos (10,000)."""
import json, glob, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; TRD = sys.argv[1]; LVD = sys.argv[2] if len(sys.argv) > 2 else None
L = []; P = L.append; rng = np.random.default_rng(110)
U = [json.loads(l) for l in open(f'{B}/{TRD}/log.jsonl')]
P(f'## 表 1 训练（{len(U)} 次更新，每次一个视频的约 22 题）：每 50 次更新的平均'); P('')
P('| 更新 | 总损失 | 问答损失（全部题） | 选择题 问答损失 | 开放题 问答损失 | 对照损失（只算参与对照的题） | 参与对照的题数（合计） | 选择题准确率 本视频 | 参与对照的题 本视频 / 别的视频 准确率 |'); P('|---|---|---|---|---|---|---|---|---|')
for a in range(0, len(U), 50):
    W = U[a:a + 50]; f = lambda k: np.mean([w[k] for w in W if w.get(k) is not None])
    P(f"| {W[0]['upd']}–{W[-1]['upd']} | {f('loss'):.3f} | {f('loss_qa'):.3f} | {f('qa_mc'):.3f} | {f('qa_oe'):.3f} | {f('loss_contrast_on_contrast_q'):.3f} | {sum(w['n_contrast'] for w in W)} | {f('acc_mc_own'):.3f} | {f('acc_own_contrast_q'):.3f} / {f('acc_other_contrast_q'):.3f} |")
P(''); P('| 更新 | LoRA 梯度范数（裁剪前） | 总梯度范数（裁剪前） | LoRA B 的范数 |'); P('|---|---|---|---|')
for a in range(0, len(U), 50):
    W = U[a:a + 50]; P(f"| {W[0]['upd']}–{W[-1]['upd']} | {np.mean([w['gn_lora'] for w in W]):.3f} | {np.mean([w['gn'] for w in W]):.3f} | {W[-1]['lora_B_norm']:.4f} |")
cnt = lambda key: ', '.join(str(g) + ' ' + str(sum(u[key] == g for u in U)) + ' 次' for g in sorted(set(u[key] for u in U)))
P(f"- 参与对照的题总计 {sum(u['n_contrast'] for u in U)}（选择题 {sum(u['n_mc'] for u in U)}）；GPU：{cnt('gpu')}；DeltaNet 后端：{cnt('dn')}")
P(f"- 每次更新平均：重写 {np.mean([u['sec']['writes'] for u in U]):.1f} 秒，读题 {np.mean([u['sec']['reads'] for u in U]):.1f} 秒，重算写入 {np.mean([u['sec']['recompute'] for u in U]):.1f} 秒；每对视频的两条流 {np.mean([u['sec_streams'] for u in U]):.0f} 秒")
V = [json.loads(l) for l in open(f'{B}/{TRD}/val.jsonl')]
NMV = {'own': '读本视频的段', 'other': '读别的视频的段', 'none': '划段区不读', 'masked_own': '遮掉细节库读本视频的段', 'masked_other': '遮掉细节库读别的视频的段', 'qonly': '只给问题'}
P(''); P(f"## 表 2 验证（10 个验证视频，{V[0]['n_mc']} 道选择题、{V[0]['n_oe']} 道开放题）：选择题答对数（准确率）/ 字母间交叉熵 / 全词表交叉熵"); P('')
P('| 验证点（卡） | ' + ' | '.join(NMV.values()) + ' | 开放题交叉熵 本视频 / 别的视频 / 不读 |'); P('|---|' + '---|' * 7)
for v in V:
    P(f"| {v['tag']}（{v.get('gpu', 'L40S（日志）')}） | " + ' | '.join((f"{v['right'][k]}（{100 * v['acc'][k]:.1f}%）/ {v['ce_mc_letters'][k]:.3f} / {v['ce_mc_fullvocab'][k]:.3f}" if k in v['right'] else '—') for k in NMV) + f" | {v['ce_oe']['own']:.3f} / {v['ce_oe']['other']:.3f} / {v['ce_oe']['none']:.3f} |")
best = max(V, key=lambda v: (v['right']['own'], -int(v['tag'][4:]) if v['tag'][4:].isdigit() else 0)); P(''); P(f"- 按规则（验证读本视频的段选择题准确率最高，相同取更早）选中：{best['tag']}（{best['right']['own']}/{best['n_mc']}）")
P(''); P(f"## 表 2b 验证集里必须看视频的选择题（盲测 3 种选项顺序答对不到 2 次，{V[0]['needs_video']['n']} 题）"); P('')
P('| 验证点 | 读本视频的段 | 读别的视频的段 | 划段区不读 | 遮掉细节库 本视频 | 遮掉细节库 别的视频 | 只给问题 | 完整读法 只有本视频对 / 只有别的视频对 | 遮掉细节库 只有本视频对 / 只有别的视频对 | 别的视频 vs 不读：只有别的对 / 只有不读对 |'); P('|---|' + '---|' * 9)
for v in V:
    n = v['needs_video']; r = n['right']
    P(f"| {v['tag']} | {r['own']} | {r['other']} | {r['none']} | {r['masked_own']} | {r['masked_other']} | {r['qonly']} | {n['full_own_only']} / {n['full_other_only']} | {n['masked_own_only']} / {n['masked_other_only']} | {n['other_only_vs_none']} / {n['none_only_vs_other']} |")
P(''); P('- 全部验证选择题上 读别的视频的段 − 划段区不读：' + '，'.join(f"{v['tag']} {v['right']['other'] - v['right']['none']:+d}" for v in V))
if LVD:
    rows = [json.loads(l) for f in sorted(glob.glob(f'{B}/{LVD}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; VV = [r for r in rows if r['kind'] == 'video']
    vid = np.array([r['video'] for r in Q]); mins = np.array([r['nC'] / 60 for r in Q]); task = np.array([r['task'] for r in Q])
    K = ['base', 'carved_none', 'own', 'other', 'masked_none', 'masked_own', 'masked_other', 'qonly']
    RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q]) for k in K}
    NM = {'base': 'B1 类底座（不划段区）', 'carved_none': '划出段区、不读段', 'own': '完整读法读本视频的段', 'other': '完整读法读别的视频的段', 'masked_none': '遮掉细节库、不读段', 'masked_own': '遮掉细节库、读本视频的段', 'masked_other': '遮掉细节库、读别的视频的段', 'qonly': '只给问题'}
    def boot(d, m):
        vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
        bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
    GR = [('全部', np.ones(len(Q), bool)), ('视频 ≤ 39 分钟', mins <= 39), ('视频 > 39 分钟', mins > 39)]
    P(''); P(f'## 表 3 LVBench {len(set(vid))} 个视频 {len(Q)} 题（{LVD}）：答对数'); P('')
    P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())} 题）' for g, m in GR) + ' |'); P('|---|' + '---|' * len(GR))
    for k in K: P(f'| {NM[k]} | ' + ' | '.join(f'{RT[k][m].sum():.0f}' for _, m in GR) + ' |')
    P(''); P('## 表 4 配对差（题数，95% 按视频自助）'); P('')
    P('| 比较 | ' + ' | '.join(g for g, _ in GR) + ' |'); P('|---|' + '---|' * len(GR))
    for a, b in (('own', 'base'), ('own', 'other'), ('own', 'carved_none'), ('carved_none', 'base'), ('masked_own', 'qonly'), ('masked_own', 'masked_none'), ('masked_own', 'masked_other')):
        P(f'| {NM[a]} − {NM[b]} | ' + ' | '.join(boot(RT[a] - RT[b], m) for _, m in GR) + ' |')
    P(''); P('## 表 5 逐题重叠'); P('')
    for a, b in (('own', 'base'), ('own', 'other'), ('masked_own', 'masked_other')):
        x, y = RT[a], RT[b]; P(f'- {NM[a]} vs {NM[b]}：都对 {int(((x == 1) & (y == 1)).sum())}，只有前者对 {int(((x == 1) & (y == 0)).sum())}，只有后者对 {int(((x == 0) & (y == 1)).sum())}，都错 {int(((x == 0) & (y == 0)).sum())}')
    P(''); P('## 表 6 按题型（答对数）'); P('')
    ks = ('base', 'own', 'other', 'masked_own', 'masked_other', 'qonly'); P('| 题型 | 题数 | ' + ' | '.join(NM[k] for k in ks) + ' |'); P('|---|---|' + '---|' * len(ks))
    for t in sorted(set(task)):
        m = task == t; P(f'| {t} | {int(m.sum())} | ' + ' | '.join(f'{RT[k][m].sum():.0f}' for k in ks) + ' |')
    P(''); P('## 表 7 分组：底座或只给问题答错的题上，本视频的段 vs 别的视频的段'); P('')
    P('| 题组 | 题数 | 读法 | 本视频的段答对 | 别的视频的段答对 | 只有本视频对 | 只有别的视频对 | 本视频 − 别的视频（配对） |'); P('|---|---|---|---|---|---|---|---|')
    for gl, gm in (('底座答错且只给问题也答错', (RT['base'] == 0) & (RT['qonly'] == 0)), ('只给问题答错', RT['qonly'] == 0), ('底座答错', RT['base'] == 0)):
        for rl, a_, b_ in (('遮掉细节库', 'masked_own', 'masked_other'), ('完整读法', 'own', 'other')):
            x, y = RT[a_][gm], RT[b_][gm]
            P(f'| {gl} | {int(gm.sum())} | {rl} | {int(x.sum())} | {int(y.sum())} | {int(((x == 1) & (y == 0)).sum())} | {int(((x == 0) & (y == 1)).sum())} | {boot(RT[a_] - RT[b_], gm)} |')
    x, y = RT['own'], RT['base']; P(''); P(f'- 完整读法读本视频的段 vs 底座：底座错、读段对 {int(((y == 0) & (x == 1)).sum())} 题；底座对、读段错 {int(((y == 1) & (x == 0)).sum())} 题')
    P(''); P(f"- 显存峰值 {max(v['gb_peak'] for v in VV)} GB；GPU {', '.join(sorted(set(v['gpu'] for v in VV)))}；预算超出最大值 {max(v['budget']['carved'] for v in VV)}")
if LVD and len(sys.argv) > 3:
    R6 = [json.loads(l) for f in sorted(glob.glob(f'{B}/{sys.argv[3]}/*.jsonl')) for l in open(f)]; Q6 = {r['id']: r for r in R6 if r['kind'] == 'q'}
    m6 = np.array([r['id'] in Q6 for r in Q]); RT6 = {k: np.array([float(np.argmax(Q6[r['id']]['lg'][k]) == r['gt']) if r['id'] in Q6 else np.nan for r in Q]) for k in ('own', 'other', 'masked_own', 'masked_other')}
    P(''); P(f'## 表 8 和 ovo-107（同样的训练，没有 LoRA）的同一读法比较（{int(m6.sum())} 题，题数差，95% 按视频自助）'); P('')
    P('| 读法 | ' + ' | '.join(g for g, _ in GR) + ' |'); P('|---|' + '---|' * len(GR))
    for k in ('own', 'other', 'masked_own', 'masked_other'): P(f'| {NM[k]}：ovo-110 − ovo-107 | ' + ' | '.join(boot(np.nan_to_num(RT[k] - RT6[k]), m & m6) for _, m in GR) + ' |')
    for gl, gm in (('底座答错且只给问题也答错', (RT['base'] == 0) & (RT['qonly'] == 0)), ('只给问题答错', RT['qonly'] == 0)):
        P(f'| {gl}：遮掉细节库 (本视频 − 别的视频) ovo-110 − ovo-107 | ' + boot(np.nan_to_num((RT['masked_own'] - RT['masked_other']) - (RT6['masked_own'] - RT6['masked_other'])), gm & m6) + ' | | |')
open(f'{B}/results/r110/an110_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
