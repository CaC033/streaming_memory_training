"""ovo-91 analysis: prints Part 1 (results/r91/part1.json) and Parts 2-3 (results/r91/lvb/v) tables -> results/r91/an91_out.md"""
import json, glob, os, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r91'
FULL = [3, 7, 11, 15, 19, 23, 27, 31]; L = []; P = L.append; rng = np.random.default_rng(91)
PN = {'untrained_m8': '未训练（ovo-85），m=8', 'trained_m8': '训练后（ovo-90），m=8', 'untrained_m1': '未训练（ovo-85 头平均），m=1', 'trained_m1': '训练后（ovo-90），m=1'}
if os.path.exists(f'{D}/part1.json'):
    J = json.load(open(f'{D}/part1.json'))
    P(f"## 表 1 片段表示是否塌缩（{J['n_tiles']} 个 30 秒块，20 个视频）"); P('')
    P('每格：块间方差 / 平均平方范数（全局均值；括号内为减去各视频自己的均值）；块两两余弦：同视频 / 跨视频。'); P('')
    P('| 表示 | WeMM 向量 | ' + ' | '.join(PN[k] for k in PN if k in J) + ' |'); P('|---|' + '---|' * (1 + sum(k in J for k in PN)))
    w = J['wemm']['stats']; keys = ['soft'] + [f'K{li}' for li in FULL] + [f'V{li}' for li in FULL]
    fmt = lambda s: f"{s['var_global']:.3f}（{s['var_within_video']:.3f}）；{s['cos_same_video']:.3f} / {s['cos_across_videos']:.3f}"
    for k in keys:
        nm = '软 token' if k == 'soft' else f'{k[0]}，第 {k[1:]} 层'
        P(f"| {nm} | {fmt(w) if k == 'soft' else ''} | " + ' | '.join(fmt(J[p][k]['stats']) for p in PN if p in J) + ' |')
    P(''); P('## 表 2 段识别（最近邻余弦）：查询 = 同一块的另一视角（块内每秒 WeMM 向量的平均）经过同一流程；候选 = 本视频全部块 + 下一个视频全部块'); P('')
    P(f"每格：命中本块 / 本视频其他块 / 别的视频。随机命中本块 = {J['wemm']['ident']['random_own']}。WeMM 向量本身：{J['wemm']['ident']['own']} / {J['wemm']['ident']['same_video']} / {J['wemm']['ident']['other_video']}"); P('')
    P('| 表示 | ' + ' | '.join(PN[k] for k in PN if k in J) + ' |'); P('|---|' + '---|' * sum(k in J for k in PN))
    for k in keys:
        nm = '软 token' if k == 'soft' else f'{k[0]}，第 {k[1:]} 层'
        P(f'| {nm} | ' + ' | '.join(f"{J[p][k]['ident']['own']:.3f} / {J[p][k]['ident']['same_video']:.3f} / {J[p][k]['ident']['other_video']:.3f}" for p in PN if p in J) + ' |')
    P('')
rows, vr = [], []
for f in sorted(glob.glob(f'{D}/lvb/v/*.jsonl')):
    for l in open(f):
        r = json.loads(l); (rows if r['kind'] == 'q' else vr).append(r)
if rows:
    G65 = pd.read_csv(f'{B}/results/r65/an65_perq.csv').set_index('id'); n = len(rows); vid = np.array([r['video'] for r in rows]); ids = [r['id'] for r in rows]
    GR = {'全部': np.ones(n, bool), '全部记住对、有界错': np.array([bool(G65.loc[i, 'strict']) for i in ids]), '有界对、全部记住错': np.array([bool(G65.loc[i, 'reverse']) for i in ids]), '两者都对': np.array([bool(G65.loc[i, 'bothright']) for i in ids])}
    RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in rows]) for k in rows[0]['lg']}
    MN = {'A_none': ('旁路前向流（带标记，切 10 条/段）', '不读片段', ''), 'B_none': ('隔离流（无标记，切 8 条/段）', '不读片段', '')}
    for meth, tag, lab in (('side', 'A', '旁路前向（ovo-89 写法）'), ('iso', 'B', '隔离 + 旋转（ovo-90 写法）')):
        for pn, pl in (('untrained', '未训练 ovo-85'), ('trained', '训练后 ovo-90')):
            for src, sl in (('own', '本视频片段'), ('other', '别的视频片段')): MN[f'{tag}_{meth}_{pn}_{src}'] = (lab, pl, sl)
    P(f'## 表 3 LVBench 答对数（{len(vr)} 个视频，{n} 题；m=8，片段区每层 512 条从细节库切出，按各写法的条目数精确切）'); P('')
    P('| 写法 | 投影层 | 读的片段 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in GR.items()) + ' |'); P('|---|---|---|' + '---|' * len(GR))
    for k, (a, b, c) in MN.items():
        if k in RT: P(f'| {a} | {b} | {c or "—"} | ' + ' | '.join(str(int(RT[k][m].sum())) for m in GR.values()) + ' |')
    def boot(d, mask):
        vv = sorted(set(vid[mask])); ix = {v: np.where((vid == v) & mask)[0] for v in vv}; e = d[mask].sum()
        bs = [sum(d[ix[vv[j]]].sum() for j in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
    P(''); P('## 表 4 本视频片段 − 别的视频片段（配对差，95% 视频自助；括号内 只本视频对·只别的视频对）'); P('')
    P('| 写法 | 投影层 | ' + ' | '.join(GR) + ' |'); P('|---|---|' + '---|' * len(GR))
    for meth, tag, lab in (('side', 'A', '旁路前向（ovo-89 写法）'), ('iso', 'B', '隔离 + 旋转（ovo-90 写法）')):
        for pn, pl in (('untrained', '未训练 ovo-85'), ('trained', '训练后 ovo-90')):
            a_, b_ = f'{tag}_{meth}_{pn}_own', f'{tag}_{meth}_{pn}_other'; d = RT[a_] - RT[b_]
            P(f'| {lab} | {pl} | ' + ' | '.join(f'{boot(d, m)}（{int((d[m] > 0).sum())}·{int((d[m] < 0).sum())}）' for m in GR.values()) + ' |')
    P(''); P('## 表 5 答题时最后一个 token 对片段区的注意力（各头平均；题目平均）'); P('')
    P('| 写法 | 投影层 | 读的片段 | 片段区总份额：前 4 层 / 后 4 层 | 组间分布熵 / log(组数)（8 层平均） | 证据组得到的份额（占片段区） / 均匀分配时 | 组数 |'); P('|---|---|---|---|---|---|---|')
    for k, (a, b, c) in MN.items():
        if k.endswith('none'): continue
        Ms, En, Ev, Eu, Gs = [], [], [], [], []
        for r in rows:
            at = r['att'][k]; Ms.append(at['mass']); Gs.append(at['G']); e_ = []
            for gl in at['groups']:
                g = np.array(gl); s = g.sum(); q = g / max(s, 1e-12); e_.append(float(-(q * np.log(q + 1e-12)).sum() / np.log(max(len(g), 2))))
            En.append(np.mean(e_))
            if at['ev_groups']:
                Ev.append(np.mean([np.array(gl)[at['ev_groups']].sum() / max(np.array(gl).sum(), 1e-12) for gl in at['groups']])); Eu.append(len(at['ev_groups']) / at['G'])
        Ms = np.array(Ms)
        P(f'| {a} | {b} | {c} | {Ms[:, :4].mean():.3f} / {Ms[:, 4:].mean():.3f} | {np.mean(En):.3f} | {np.mean(Ev):.3f} / {np.mean(Eu):.3f}（{len(Ev)} 题） | {np.mean(Gs):.1f} |')
    P(''); I = [v['info'] for v in vr]
    P(f"- 预算：逐块'流+片段−底座'最大值 旁路流 {max(x['side']['budget']['over_base_max'] for x in I)}，隔离流 {max(x['iso']['budget']['over_base_max'] for x in I)}；结束时每层片段条目 旁路 {np.mean([x['side']['entries_end'] for x in I]):.0f}，隔离 {np.mean([x['iso']['entries_end'] for x in I]):.0f}")
    P(f"- GPU 计时合计 {sum(sum(v['sec'].values()) for v in vr) / 3600:.2f} 小时；" + ', '.join(sorted(set(v['gpu'] for v in vr))))
open(f'{D}/an91_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
