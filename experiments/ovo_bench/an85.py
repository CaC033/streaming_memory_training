"""ovo-85 NExT-QA analysis: tables from results/r85/runs/*.json and held-out per-question files (video bootstrap 10,000)."""
import json, glob, os, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; D = f'{B}/results/r85/runs'
MAIN = sys.argv[1] if len(sys.argv) > 1 else 'all'
RUNS = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(f'{D}/*.json'))}
NM = {'own': '本片段软 token', 'other': '别的留出视频的软 token', 'secavg': '逐秒编码再平均', 'meanvec': '训练集平均向量', 'empty': '空的画面块（无软 token）',
      'qonly': '只给问题', 'teacher': '老师（原始画面）'}
L = []; P = lambda s='': L.append(s)
def row_qa(s, m): return f"{s[m]['right']} | {s[m]['acc']:.3f} | {s[m]['agree_teacher']:.3f} | {s[m]['kl_teacher']:.3f} | {s[m]['right_teacher_wrong']} | {s[m]['wrong_teacher_right']}"
P('## 运行一览'); P(); P('| 运行 | 训练窗 | 训练视频 | 训练题 | 步数 | 取第几步 | λ（隐藏/答案/对比） | 分钟 |'); P('|---|---|---|---|---|---|---|---|')
for n, r in RUNS.items(): P(f"| {n} | {r['train_windows']} | {r['train_videos']} | {r['train_q']} | {r['cfg']['steps']} | {r['best_step']} | {r['cfg']['lam']} | {r['minutes']} |")
for n, r in RUNS.items():
    for ev in ('train', 'dev', 'held'):
        if f'{ev}_qa' not in r: continue
        s = r[f'{ev}_qa']; P(); P(f'## {n}：{ {"train": "训练集", "dev": "调参集", "held": "留出集"}[ev]} 答题（{s["own"]["n"]} 题）'); P()
        P('| 条件 | 答对 | 答对率 | 与老师一致 | 对老师分布 KL | 它对、老师错 | 它错、老师对 |'); P('|---|---|---|---|---|---|---|')
        for m in [m for m in ['own', 'other', 'secavg', 'meanvec', 'empty', 'qonly', 'teacher'] if m in s]: P(f'| {NM[m]} | {row_qa(s, m)} |')
        d = r.get(f'{ev}_desc')
        if d:
            P(); P('描述（老师强制，逐 token）：' + '；'.join(f"{NM[m]} KL {d[m]['kl']:.3f}、首选一致 {d[m]['top1_agree']:.3f}" for m in ['own', 'other', 'meanvec', 'secavg'] if m in d)
              + f"；对比头检索第 1 名命中 {d['retrieval_top1']:.3f}（{d['retrieval_n']} 窗，随机 {1 / d['retrieval_n']:.4f}）")
if MAIN in RUNS and os.path.exists(f'{D}/{MAIN}_held_perq.jsonl'):
    R = [json.loads(l) for l in open(f'{D}/{MAIN}_held_perq.jsonl')]; modes = [m for m in ['own', 'other', 'secavg', 'meanvec', 'empty', 'qonly', 'teacher'] if m in R[0]]
    gt = np.array([x['gt'] for x in R]); C = {m: (np.array([np.argmax(x[m]) for x in R]) == gt).astype(int) for m in modes}
    tw = C['teacher'] == 0; vids = sorted(set(x['video'] for x in R)); vi = np.array([vids.index(x['video']) for x in R]); ix = [np.where(vi == k)[0] for k in range(len(vids))]
    rng = np.random.default_rng(85); BS = [np.concatenate([ix[j] for j in rng.integers(0, len(vids), len(vids))]) for _ in range(10000)]
    def ci(d):
        e = d.sum(); b = [d[s].sum() for s in BS]; lo, hi = np.percentile(b, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
    P(); P(f'## {MAIN}：留出集配对差（按视频重抽样 10,000 次，95% 区间；{len(R)} 题、{len(vids)} 个视频）'); P()
    P('| 比较 | 答对题数差 | 只前者对 / 只后者对 |'); P('|---|---|---|')
    for b in [m for m in modes if m != 'own']:
        d = C['own'] - C[b]; P(f"| {NM['own']} − {NM[b]} | {ci(d)} | {int(((C['own'] == 1) & (C[b] == 0)).sum())} / {int(((C['own'] == 0) & (C[b] == 1)).sum())} |")
    P(); P('老师答错的题上（它对、老师错），本片段减对照：')
    for b in [m for m in modes if m not in ('own', 'teacher')]:
        d = (C['own'] - C[b]) * tw; P(f"- 减{NM[b]}：{ci(d)}（本片段 {int((C['own'] * tw).sum())}，对照 {int((C[b] * tw).sum())}，老师错 {int(tw.sum())} 题）")
    TY = {'C': ('CW', 'CH'), 'T': ('TN', 'TC', 'TP'), 'D': ('DO', 'DL', 'DC')}; TZ = {'C': '因果', 'T': '时间', 'D': '描述'}
    P(); P('| 题型 | 题数 | ' + ' | '.join(NM[m] for m in modes) + ' |'); P('|' + '---|' * (len(modes) + 2))
    for k, ts in TY.items():
        m_ = np.array([x['type'] in ts for x in R]); P(f'| {TZ[k]} | {m_.sum()} | ' + ' | '.join(str(int(C[m][m_].sum())) for m in modes) + ' |')

AB = [n for n in ['all', 'abl_noce', 'abl_distill'] if os.path.exists(f'{D}/{n}_held_perq.jsonl')]
if len(AB) > 1:
    AZ = {'all': '全部损失（隐藏 3、答案 2、对比 0.5）', 'abl_noce': '去掉答案交叉熵（隐藏 3、答案 0、对比 0.5）', 'abl_distill': '只蒸馏（隐藏 3、答案 0、对比 0）'}
    PQ = {n: [json.loads(l) for l in open(f'{D}/{n}_held_perq.jsonl')] for n in AB}
    assert all([x['key'] for x in PQ[n]] == [x['key'] for x in PQ[AB[0]]] for n in AB)
    R0 = PQ[AB[0]]; gt = np.array([x['gt'] for x in R0]); tch = (np.array([np.argmax(x['teacher']) for x in R0]) == gt).astype(int)
    vids = sorted(set(x['video'] for x in R0)); vi = np.array([vids.index(x['video']) for x in R0]); ix = [np.where(vi == k)[0] for k in range(len(vids))]
    rng = np.random.default_rng(851); BS = [np.concatenate([ix[j] for j in rng.integers(0, len(vids), len(vids))]) for _ in range(10000)]
    def ci(d):
        e = d.sum(); b = [d[s].sum() for s in BS]; lo, hi = np.percentile(b, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
    P(); P('## 三种损失并排（留出集 1,751 题；同数据、同 1,409 步）'); P()
    P('| 运行 | 本片段 | 别的片段 | 逐秒平均 | 训练集平均向量 | 空块 | 只给问题 | 老师 | 它对老师错（本片段 / 别的片段 / 空块） | 与老师一致 | 描述 KL 本片段 / 别的片段 | 检索第 1 名 |'); P('|' + '---|' * 12)
    for n in AB:
        s_ = RUNS[n]['held_qa']; d_ = RUNS[n]['held_desc']
        P(f"| {AZ[n]} | {s_['own']['right']} | {s_['other']['right']} | {s_['secavg']['right']} | {s_['meanvec']['right']} | {s_['empty']['right']} | {s_['qonly']['right']} | {s_['teacher']['right']} | "
          f"{s_['own']['right_teacher_wrong']} / {s_['other']['right_teacher_wrong']} / {s_['empty']['right_teacher_wrong']} | {s_['own']['agree_teacher']:.3f} | {d_['own']['kl']:.3f} / {d_['other']['kl']:.3f} | {d_['retrieval_top1']:.3f} |")
    P(); P('配对差（本片段软 token，按视频重抽样 10,000 次）：')
    C_ = {n: (np.array([np.argmax(x['own']) for x in PQ[n]]) == gt).astype(int) for n in AB}
    O_ = {n: (np.array([np.argmax(x['other']) for x in PQ[n]]) == gt).astype(int) for n in AB}
    for i_, a_ in enumerate(AB):
        for b_ in AB[i_ + 1:]:
            d = C_[a_] - C_[b_]; P(f"- {AZ[a_]} − {AZ[b_]}：{ci(d)}（只前者对 {int(((C_[a_] == 1) & (C_[b_] == 0)).sum())} / 只后者对 {int(((C_[a_] == 0) & (C_[b_] == 1)).sum())}）")
    for n in AB:
        d = (C_[n] - O_[n]) * (1 - tch); P(f"- {AZ[n]}：老师错的题上 本片段 − 别的片段 {ci(d)}；本片段 − 别的片段（全部题）{ci(C_[n] - O_[n])}")

open(f'{B}/results/r85/an85_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
