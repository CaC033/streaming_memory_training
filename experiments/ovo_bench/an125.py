"""ovo-125 summary (the report copies these tables). Inputs: results/r125/{segs,cands}.json, smoke_checks.json, <arm>/{log,val}.jsonl, selected.json,
eval/nm_<W>.jsonl, eval/<W>_lvb.jsonl, eval/<W>_cap.json (W = P104 ovo-104 final.pt, A, B = selected checkpoints, Afinal / Bfinal when different);
items results/r124/items.json and WeMM text vectors results/r124/wemm_text.npz (ovo-124); detail store = results/r123/lvb/*.jsonl, key r0: main definition
= wrong in the original option order; second definition = wrong after summing the four option orders' scores (131). Intervals: bootstrap over source videos (near-miss: 30; LVBench: 20), seed 125, 5,000 draws."""
import json, os, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r125'; L = []; P = L.append
WN = dict(P104='ovo-104 的投影层（final.pt）', B2='B2：描述损失 + WeMM 排序蒸馏（与 ovo-104 相同的数据和步数，最后一步）', A='A：只用描述损失（挑出的检查点）', B='B：描述损失 + WeMM 排序蒸馏（挑出的检查点）', Afinal='A 的最后一步', Bfinal='B 的最后一步')
for _a in ('A', 'B'):
    if os.path.exists(f'{R}/{_a}/selected.json'):
        _s = json.load(open(f'{R}/{_a}/selected.json')); WN[_a] = WN[_a].replace('挑出的检查点', f"挑出的第 {_s['best_step']} 次更新")
        if _s.get('cancelled'): WN[f'{_a}final'] = f"{_a} 的最后一个检查点（第 {_s['last_step']} 次更新；训练在此之后被取消）"
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'; fr = lambda t: f'{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]'; fd = lambda t: f'{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]'
def jl(f, key='step'):
    d = {}
    if os.path.exists(f):
        for r in map(json.loads, open(f)): d[r[key]] = r
    return [d[k] for k in sorted(d)]
P('# ovo-125 汇总（an125.py 输出）'); P('')
# ---------------- 1 data
SG = json.load(open(f'{R}/segs.json')); ST = SG['stats']; P('## 1 数据'); P('')
P(f"- 最初按文件日期取到的名单（任务书写的 11,647 / 151；后来查 ovo-104 的训练日志，它实际训练的是其中 150 条流的 11,568 个片段，多出的一条是 v0150）：{ST['streams']} 条训练流、{ST['segments_ovo104']} 个片段、{ST['videos_ovo104']} 个源视频；后来补编码而没有加入的流 {ST['streams_left_out_encoded_later']} 条（{'、'.join(SG['late'])}）。")
P(f"- 去掉验证流里出现过的 Vript 训练视频：" + '、'.join(f"{v} {ST['removed_' + v]} 个片段" for v in SG['removed_videos']) + '。')
P(f"- 最初的设置（已取消的 A、B 两次训练用）：留出 {ST['held_videos']} 个源视频、{ST['held_segments']} 个片段只用于挑检查点，训练 {ST['train_videos']} 个源视频、{ST['train_segments']} 个片段；这份 11,647 的名单里含 ovo-104 训练之后才编码的流 v0150 的 79 个片段。")
_T = [i for i, x in enumerate(SG['segs']) if x['stream'] != 'v0150']; P(f"- 进入评测的训练（B2）用 ovo-104 当时实际训练的名单：{len(_T)} 个片段、{len({SG['segs'][i]['stream'] for i in _T})} 条流、{len({SG['segs'][i]['video'] for i in _T})} 个源视频，不含 v0150，不留出。")
P(f"- 句子：Vript 描述里的句子 {ST['vript_sentences']} 句（平均 {ST['vript_sentence_tokens_mean']} 个 token；每个片段最多 4 句，有 4 / 3 / 2 / 1 / 0 句的片段数 {ST.get('own_sentences_4', 0)} / {ST.get('own_sentences_3', 0)} / {ST.get('own_sentences_2', 0)} / {ST.get('own_sentences_1', 0)} / {ST.get('own_sentences_0', 0)}）；VideoMarathon 训练题的选项陈述 {ST['vmt_statements']} 句（来自 {ST['vmt_questions_used']} 道题，平均 {ST['vmt_statement_tokens_mean']} 个 token）。"); P('')
if os.path.exists(f'{R}/cands.json'):
    CJ = json.load(open(f'{R}/cands.json')); c = CJ['counts']; n_ = CJ['with_ranking']; TN = ['本片段描述的句子', '别的源视频里 WeMM 最相近片段的句子', '同一源视频另一时刻（不相似）的句子', '随机别的视频的句子', 'VideoMarathon 选项陈述']
    P(f"候选句子（每个片段 16 句；有排序损失的片段 {n_} 个，其中训练 {CJ['train_with_ranking']}、留出 {CJ['held_with_ranking']}）："); P(''); P('| 种类 | 平均每个片段几句 | 与本片段向量的 WeMM 余弦（平均） | 老师分给这一类的概率（平均） |'); P('|---|---|---|---|')
    for t in range(5): P(f"| {TN[t]} | {c.get(f'type{t}', 0) / n_:.2f} | {CJ['cos_mean_by_type'][str(t)]:.3f} | {CJ['teacher_mass_by_type'][str(t)]:.3f} |")
    P(''); P(f"- “WeMM 认为差不多匹配”的排除规则：句子与本片段向量的余弦 ≥ 本片段自己句子的平均余弦 − {CJ['margin']}；相近片段的句子里被排除的 {c['hard_sentences_excluded']} / {c['hard_sentences_seen']}。同一视频的句子只取片段向量余弦 < {CJ['same_video_max_cos']} 的片段；取得到同一视频句子的片段 {c['segments_with_same_video_sentences']} 个。")
    _cz = np.load(f'{R}/cands.npz'); _src = {}
    for x in SG['segs']:
        for s in x['own']: _src.setdefault(s, set()).add(x['stream'])
    _o = [s for s, v in _src.items() if v == {'v0150'}]; _T2 = [i for i, x in enumerate(SG['segs']) if x['stream'] != 'v0150']; _m = np.isin(_cz['C'][_T2], _o)
    P(f"- B2 的 {len(_T2)} 个片段里有排序损失的 {int(_cz['rank'][_T2].sum())} 个；它们的候选句子共 {_m.size} 个位置，其中 {int(_m.sum())} 个位置（{int(_m.any(1).sum())} 个片段）用的是只出现在 v0150 描述里的句子（只是文字，作为不对的候选；v0150 的视频向量没有用到）。")
    P(f"- 老师的温度 τ_t = {CJ['tau_t']:.4f}（规则：训练片段上老师第一名概率的中位数 = 0.5；实际 {CJ['teacher_top1_median_train']:.3f}）；老师第一名是本片段句子的比例 {CJ['teacher_top1_is_own']:.3f}；老师分布的平均熵 {CJ['teacher_entropy_mean']:.3f}（均匀分布 {np.log(16):.3f}）。"); P('')
if os.path.exists(f'{R}/smoke_checks.json'):
    SM = json.load(open(f'{R}/smoke_checks.json')); s0 = SM['step0']; a = SM['desc_ce_batched_vs_one_by_one']; b = SM['rank_delta_batched_vs_one_by_one']; o4 = SM['ovo104_projector_vs_teacher']
    P(f"- 冒烟作业 {SM['job']}（{SM['gpu']}）：第 0 步（新初始化的投影层）描述交叉熵 {s0['desc_ce']:.3f}、排序 KL {s0['kl']:.3f} → 两项大小相等的 λ = {s0['lambda_equal_size']:.2f}；每次更新 A {SM['sec_per_update_A']} 秒、B {SM['sec_per_update_B']} 秒（其中排序部分 {SM['sec_rank_B']} 秒），显存峰值 A {SM['gb_A']} GB、B {SM['gb_B']} GB。")
    P(f"- 成批算与逐个算（ovo-104 的投影层）：描述交叉熵 {a['batched_mean']:.4f} 对 {a['one_by_one_mean']:.4f}（逐个样本最大差 {a['maxdiff']:.4f}）；排序用的 Δ {b['rows']} 个值最大差 {b['maxdiff']:.4f}、平均差 {b['meandiff']:.4f}，第一名相同 {b['same_top1']} / {b['of']} 个片段。ovo-104 的投影层对老师（{o4['n']} 个训练片段，τ_s = {s0['tau_s0']}）：KL {o4['kl_at_tau_s0']:.3f}，第一名与老师相同的比例 {o4['top1_agrees']:.3f}。"); P('')
# ---------------- 2 training
P('## 2 训练过程'); P(''); SEL = {}
V104 = {0 if r['tag'] == 'init' else (2892 if r['tag'] == 'final' else int(r['tag'][4:])): r for r in map(json.loads, open(f'{B}/results/r104/warm/val.jsonl'))}
for arm in ('B2', 'A', 'B'):
    G = jl(f'{R}/{arm}/log.jsonl'); V = jl(f'{R}/{arm}/val.jsonl')
    if not G: continue
    if arm == 'B2':
        sj = json.load(open(f'{R}/B2/selected.json')) if os.path.exists(f'{R}/B2/selected.json') else None; SEL[arm] = sj; VD = {r['step']: r for r in V}; c5 = f'{R}/eval/B2_cap.json'
        if os.path.exists(c5): c_ = json.load(open(c5)); VD[2892] = dict(step=2892, ce_own=c_['ce_own'], ce_other=c_['ce_other'], own_lt_other=c_['own_lt_other'], tau_s=sj['tau_s_final'] if sj else float('nan'))
        P(f"### 版本 B2（进入评测的那次训练）：与 ovo-104 相同的 11,568 个片段、相同的顺序和 2,892 次更新；已记录 {len(G)} 次更新；作业 {'、'.join(sorted(set(x['job'] for x in G)))}；GPU {'、'.join(sorted(set(x['gpu'].replace('NVIDIA ', '') for x in G)))}；每次更新平均 {np.mean([x['sec'] for x in G]):.2f} 秒（其中排序部分 {np.mean([x['sec_rank'] for x in G]):.2f} 秒）；λ = {sj['lam'] if sj else 1.8}"); P('')
        P('| 更新 | 训练：描述交叉熵（这 500 次的平均） | 训练：排序 KL | 训练：第一名与老师相同 | τ_s | ovo-104 的验证 400 组：本段描述交叉熵 / 别的段 / 本段更低的组数 | ovo-104 当时在同一步的验证（本段 / 别的段 / 组数） |'); P('|---|---|---|---|---|---|---|')
        for s in sorted(VD):
            w = [x for x in G if s - 500 < x['step'] <= s]; v = VD[s]; o = V104.get(s)
            P(f"| {s} | {np.mean([x['ce'] for x in w]):.3f} | {np.mean([x['kl'] for x in w]):.3f} | {np.mean([x['top1'] for x in w]):.3f} | {v['tau_s']:.3f} | {v['ce_own']:.3f} / {v['ce_other']:.3f} / {v['own_lt_other']} | " + (f"{o['ce_own']:.3f} / {o['ce_other']:.3f} / {o['own_lt_other']}" if o else '–') + ' |')
        P(''); P('（验证检查只作记录，不用于挑选；用最后一步的权重。第 2,892 次更新一行来自评测作业。ovo-104 当时的训练描述交叉熵见其报告。）'); P(''); continue
    sj = json.load(open(f'{R}/{arm}/selected.json')) if os.path.exists(f'{R}/{arm}/selected.json') else None; SEL[arm] = sj
    P(f"### 版本 {arm}（已取消，不进入评测）：{len(G)} 次更新 × 16 个片段；作业 {'、'.join(sorted(set(x['job'] for x in G)))}；GPU {'、'.join(sorted(set(x['gpu'].replace('NVIDIA ', '') for x in G)))}；每次更新平均 {np.mean([x['sec'] for x in G]):.2f} 秒" + (f"；λ = {sj['lam']}" if sj and arm == 'B' else '')); P('')
    P('| 更新 | 训练：描述交叉熵（这一段的平均） | 训练：排序 KL | 训练：第一名与老师相同 | τ_s | 留出片段：本段描述交叉熵 / 别的段 / 本段更低的个数（共 200） | 留出片段：排序 KL / 第一名与老师相同 / 第一名是本片段句子 | 挑检查点用的量 |'); P('|---|---|---|---|---|---|---|---|')
    VD = {r['step']: r for r in V}
    for s in sorted(VD):
        w = [x for x in G if s - 250 < x['step'] <= s] if s else []; v = VD[s]
        P(f"| {s} | " + (f"{np.mean([x['ce'] for x in w]):.3f} | {np.mean([x['kl'] for x in w]):.3f} | {np.mean([x['top1'] for x in w]):.3f}" if w else '– | – | –') + f" | {v['tau_s']:.3f} | {v['ce_own']:.3f} / {v['ce_other']:.3f} / {v['own_lt_other']} | {v['kl']:.3f} / {v['top1_agrees_with_teacher']:.3f} / {v['own_sentence_on_top']:.3f} | {v['sel']:.3f}" + ('（挑中）' if sj and s == sj['best_step'] else '') + ' |')
    P('')
    if sj and sj.get('cancelled'): P(f"版本 {arm} 的训练作业在第 {sj['last_step']} 次更新的检查点之后被取消（用户决定、lead 执行；训练记录到第 {sj['updates_logged']} 次更新，计划 {sj['steps']} 次），没有重跑；检查点在第 250–{sj['last_step']} 次更新里按原规则挑。"); P('')
    if sj: P(f"挑检查点的规则：{'留出片段上本片段描述交叉熵最低' if arm == 'A' else '留出片段上（本片段描述交叉熵 + λ × 排序 KL）最低'} → 第 {sj['best_step']} 次更新。" + ('（版本 A 的排序 KL 用固定的 τ_s = 0.25 算，只作参考，不参与挑选。）' if arm == 'A' else '')); P('')
# ---------------- 3 near-miss
IT = json.load(open(f'{B}/results/r124/items.json'))['items']; KS = ('own', 'n1', 'n2', 'n3'); n = len(IT); vids = sorted({it['video'] for it in IT}); cl = np.array([vids.index(it['video']) for it in IT]); NS = len(vids); Wt = np.random.default_rng(125).multinomial(NS, [1 / NS] * NS, size=5000)
def rate(w, cl=cl, NS=NS, Wt=Wt):
    w = np.asarray(w, float); a = np.bincount(cl, weights=w, minlength=NS); b = np.bincount(cl, minlength=NS).astype(float); return (a.sum() / b.sum(), *np.percentile((Wt @ a) / (Wt @ b), [2.5, 97.5]))
SC = {}; MT = {}
for W in WN:
    f = f'{R}/eval/nm_{W}.jsonl'
    if not os.path.exists(f): continue
    rows = list(map(json.loads, open(f))); q = {r['id']: r for r in rows if r['kind'] == 'q'}; MT[W] = next(r for r in rows if r['kind'] == 'meta')
    A_ = np.array([[q[it['id']][f'own_seg:{k}'] for k in KS] for it in IT]); N_ = np.array([[q[it['id']][f'none:{k}'] for k in KS] for it in IT]); T_ = np.array([[q[it['id']]['own_seg:own']] + [q[it['id']][f'{k}_seg:own'] for k in KS[1:]] for it in IT])
    SC[W] = dict(B=A_ - N_, A=A_, T=T_, none_again=float(max(abs(q[it['id']]['none_again:own'] - q[it['id']]['none:own']) for it in IT)), N=N_)
WE = None
if os.path.exists(f'{B}/results/r124/wemm_text.npz'):
    Et = np.load(f'{B}/results/r124/wemm_text.npz')['E']; Et = Et / np.linalg.norm(Et, axis=1, keepdims=True); ix = {s: i for i, s in enumerate(json.load(open(f'{B}/results/r124/wemm_text_sents.json')))}; TW = {}
    def vec(stream, t):
        if stream not in TW: w = np.load(f'{B}/results/r104/tiles/{stream}.npz')['tile'].astype(np.float32); TW[stream] = w / np.linalg.norm(w, axis=1, keepdims=True)
        return TW[stream][t]
    WE = np.array([[float(Et[ix[it[k]['sent']]] @ vec(it['stream'], it['t'])) for k in KS] for it in IT])
if SC:
    P('## 3 相近描述表（ovo-124 的 600 个 Vript 验证片段，30 个源视频；给本片段的记录，本片段那句胜出的比例 [95% 区间]；不加 LoRA）'); P('')
    for key, nm in (('B', '分数 B（给片段记录的每 token 平均对数似然 − 不给时的值；主）'), ('A', '分数 A（不减）')):
        P(f'### {nm}'); P(''); P('| 投影层 | 对别的源视频的一句 | 对同一源视频另一时刻的一句 | 对 WeMM 最相近的别的视频片段的一句 | 四选一（随机 0.25） |'); P('|---|---|---|---|---|')
        for W in SC: s = SC[W][key]; P(f"| {WN[W]} | " + ' | '.join(fr(rate(s[:, 0] > s[:, j])) for j in (1, 2, 3)) + f" | {fr(rate(s.argmax(1) == 0))} |")
        if WE is not None and key == 'B': P('| WeMM 余弦（不经过 Qwen；ovo-124 的参照） | ' + ' | '.join(fr(rate(WE[:, 0] > WE[:, j])) for j in (1, 2, 3)) + f" | {fr(rate(WE.argmax(1) == 0))} |")
        P(''); P('两两之差（同一批题配对）：'); P(''); P('| 比较 | 对别的源视频 | 对同一源视频另一时刻 | 对 WeMM 最相近的别的视频片段 | 四选一 |'); P('|---|---|---|---|---|')
        for a, b in (('B2', 'P104'), ('B', 'A'), ('A', 'P104'), ('B', 'P104'), ('Bfinal', 'Afinal'), ('Bfinal', 'B'), ('Afinal', 'A')):
            if a in SC and b in SC: x, y = SC[a][key], SC[b][key]; P(f"| {a} − {b} | " + ' | '.join(fd(rate((x[:, 0] > x[:, j]).astype(float) - (y[:, 0] > y[:, j]).astype(float))) for j in (1, 2, 3)) + f" | {fd(rate((x.argmax(1) == 0).astype(float) - (y.argmax(1) == 0).astype(float)))} |")
        P('')
    P('### 转置比较（同一句，用本片段的记录读 对 用别的片段的记录读；胜出比例）'); P(''); P('| 投影层 | 对别的源视频的片段 | 对同一源视频另一时刻的片段 | 对 WeMM 最相近的别的视频片段 | 四个片段里本片段最高 |'); P('|---|---|---|---|---|')
    for W in SC: s = SC[W]['T']; P(f"| {WN[W]} | " + ' | '.join(fr(rate(s[:, 0] > s[:, j])) for j in (1, 2, 3)) + f" | {fr(rate(s.argmax(1) == 0))} |")
    P(''); P('给本片段记录后各句每 token 平均对数似然的提高（本句 / 别的视频 / 同一视频另一时刻 / 最相近的别的视频片段）：' + '；'.join(f"{W} {' / '.join(f'{SC[W][chr(66)][:, j].mean():+.3f}' for j in range(4))}" for W in SC)); P('')
# ---------------- 4 LVBench
def loadq(f): return {str(r['id']): r for r in map(json.loads, open(f)) if r.get('kind') == 'q'} if os.path.exists(f) else None
def right(lg, gt, n_, w, avg):
    if not avg: return int(int(np.argmax(lg[f'{w}@o0'])) == gt)
    s = np.zeros(n_)
    for k in range(n_):
        sc = lg[f'{w}@o{k}']
        for p in range(n_): s[(p + k) % n_] += sc[p]
    return int(int(np.argmax(s)) == gt)
Q = {W: loadq(f'{R}/eval/{W}_lvb.jsonl') for W in WN}; Q = {W: q for W, q in Q.items() if q}; RES = {}
if Q:
    DS = {}
    for f in sorted(glob.glob(f'{B}/results/r123/lvb/*.jsonl')): DS.update(loadq(f))
    q0 = next(iter(Q.values())); ids = sorted(q0); lv = sorted({q0[i]['video'] for i in ids}); cl2 = np.array([lv.index(q0[i]['video']) for i in ids]); NS2 = len(lv); Wt2 = np.random.default_rng(125).multinomial(NS2, [1 / NS2] * NS2, size=5000)
    def est(v, m=None):
        v_ = np.asarray(v, float) * (1 if m is None else m); return (v_.sum(), *np.percentile(Wt2 @ np.bincount(cl2, weights=v_, minlength=NS2), [2.5, 97.5]))
    wrong = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 4, 'r0', False) for i in ids], float); okm = 1 - wrong; wrong4 = np.array([1 - right(DS[i]['lg'], DS[i]['gt'], 4, 'r0', True) for i in ids], float)
    P('## 4 LVBench 314 题，只给证据段，只用投影层（不加 LoRA；ovo-117 的读法；逐题读）'); P('')
    P(f"“细节库答错的题”的主定义：ovo-123 的细节库单独读（results/r123/lvb，r0）、原选项顺序答错的 {int(wrong.sum())} 题（答对 {int(okm.sum())} 题）；第二个定义：同一读法四种选项顺序分数相加后答错的 {int(wrong4.sum())} 题。两个定义共有 {int((wrong * wrong4).sum())} 题。"); P('')
    for avg, nm in ((False, '原选项顺序（官方计分，主数）'), (True, '四种选项顺序分数相加')):
        X = {W: {w: np.array([right(q[i]['lg'], q[i]['gt'], q[i]['n_opt'], w, avg) for i in ids], float) for w in ('none', 'own', 'other')} for W, q in Q.items()}; RES[avg] = X
        P(f'### {nm}'); P(''); P('| 投影层 | 只给问题 | 读本视频的证据段 | 读别的视频的段 | 本 − 别 [95% 区间] | 本 − 只给问题 [95% 区间] | 细节库答错的题（主定义）：本 / 别 | 其上 本 − 别 [95% 区间] | 细节库答错的题（第二个定义）：本 / 别 | 其上 本 − 别 [95% 区间] | 细节库答对的题（主定义）：本 / 别 |'); P('|' + '---|' * 11)
        for W, x in X.items(): d = x['own'] - x['other']; P(f"| {WN[W]} | {int(x['none'].sum())} | {int(x['own'].sum())} | {int(x['other'].sum())} | {f3(est(d))} | {f3(est(x['own'] - x['none']))} | {int((x['own'] * wrong).sum())} / {int((x['other'] * wrong).sum())} | {f3(est(d, wrong))} | {int((x['own'] * wrong4).sum())} / {int((x['other'] * wrong4).sum())} | {f3(est(d, wrong4))} | {int((x['own'] * okm).sum())} / {int((x['other'] * okm).sum())} |")
        P(''); P('两两之差（同一批题配对）：'); P(''); P('| 比较 | 读本视频 [95% 区间] | 读别的视频 | 本 − 别 | 细节库答错的题（主定义）上：读本视频 | 细节库答错的题（主定义）上：本 − 别 | 细节库答错的题（第二个定义）上：本 − 别 |'); P('|' + '---|' * 7)
        for a, b in (('B2', 'P104'), ('B', 'A'), ('A', 'P104'), ('B', 'P104'), ('Bfinal', 'Afinal'), ('Bfinal', 'B'), ('Afinal', 'A')):
            if a in X and b in X: o = X[a]['own'] - X[b]['own']; ot = X[a]['other'] - X[b]['other']; P(f"| {a} − {b} | {f3(est(o))} | {f3(est(ot))} | {f3(est(o - ot))} | {f3(est(o, wrong))} | {f3(est(o - ot, wrong))} | {f3(est(o - ot, wrong4))} |")
        P('')
    P('（' + '；'.join(f"{W}：作业 {json.loads(open(f'{R}/eval/{W}_lvb.jsonl').readlines()[-1]).get('job', '?')}" for W in Q) + '）'); P('')
# ---------------- 5 caption
caps = {W: json.load(open(f'{R}/eval/{W}_cap.json')) for W in WN if os.path.exists(f'{R}/eval/{W}_cap.json')}
if caps:
    P('## 5 验证集描述交叉熵（ovo-104 的 400 组；越低越好）'); P(''); P('| 投影层 | 写本段 | 写别的视频的段 | 本段 − 别的段 | 本段更低的组数 / 400 |'); P('|---|---|---|---|---|')
    for W, c_ in caps.items(): P(f"| {WN[W]} | {c_['ce_own']:.3f} | {c_['ce_other']:.3f} | {c_['ce_own'] - c_['ce_other']:+.3f} | {c_['own_lt_other']} |")
    P(''); P('（ovo-104 当时的记录：2.104 / 2.580 / 398。）'); P('')
# ---------------- 6 checks
P('## 6 核对'); P('')
for W in SC: P(f"- {WN[W]}：相近描述打分作业 {MT[W]['job']}（{MT[W]['gpu']}，{MT[W]['sec']} 秒）；不给片段记录的分数重算的最大差 {SC[W]['none_again']:.6f}。")
if 'P104' in SC:
    s = SC['P104']['B']; P(f"- ovo-104 的投影层在本作业里的相近描述结果（分数 B）：{(s[:, 0] > s[:, 1]).mean():.3f} / {(s[:, 0] > s[:, 2]).mean():.3f} / {(s[:, 0] > s[:, 3]).mean():.3f}，四选一 {(s.argmax(1) == 0).mean():.3f}；ovo-124 当时是 0.893 / 0.628 / 0.743，四选一 0.493。")
if False in RES and 'P104' in RES[False]: x = RES[True]['P104']; P(f"- ovo-104 的投影层在 LVBench 上（四种顺序相加；只给问题 / 本 / 别）：{int(x['none'].sum())} / {int(x['own'].sum())} / {int(x['other'].sum())}；ovo-117 当时是 69 / 82 / 70。")
for f in sorted(glob.glob(f'{R}/logs/m125n_*.out')):
    for l in open(f):
        if l.startswith('NONE'): d = json.loads(l[4:]); P(f"- 不给片段的对数似然预计算（作业 {d['job']}，{d['gpu']}，{d['sec']} 秒）：{d['n']} 句，平均 {d['mean']:.3f}（Vript 句子 {d['mean_vript']:.3f}，选项陈述 {d['mean_vmt']:.3f}）；成批算与逐个算在 {d['checked']} 句上最大差 {d['batched_vs_one_by_one_maxdiff']:.4f}、平均差 {d['batched_vs_one_by_one_meandiff']:.4f}。")
for f in sorted(glob.glob(f'{R}/logs/m125wt*_*.out')):
    for l in open(f):
        if l.startswith('WEMM_TEXT'): d = json.loads(l[len('WEMM_TEXT'):]); P(f"- WeMM 文字编码第 {d['part']} 份（作业 {d['job']}，{d['gpu']}）：{d['n']} 句、{d['sec']} 秒；单独编码与成批编码的余弦 {d['single_vs_batched_cos']:.5f}。")
P('')
# ---------------- 7 reading
P('## 7 事先写定的读法（E/frozen_first_tests.jsonl，sha 0a4b87c33db4；改动 sha 39dadd2ed87e：门槛不变，比较对象由“B 对 A”改为“B2 对 ovo-104 的 final.pt”）'); P('')
if 'B2' in SC and 'P104' in SC and False in RES and 'B2' in RES[False] and 'P104' in RES[False]:
    x, y = SC['B2']['B'], SC['P104']['B']; d3 = rate((x[:, 0] > x[:, 3]).astype(float) - (y[:, 0] > y[:, 3]).astype(float)); c1 = d3[0] >= 0.05 and d3[1] > 0; dd = {}
    for avg in (False, True): X = RES[avg]; dd[avg] = est((X['B2']['own'] - X['B2']['other']) - (X['P104']['own'] - X['P104']['other']))
    c2 = dd[False][0] > 0
    P(f"- (i) “WeMM 最相近的别的视频片段”那一组的胜出比例（分数 B），B2 − ovo-104：{fd(d3)}（{(y[:, 0] > y[:, 3]).mean():.3f} → {(x[:, 0] > x[:, 3]).mean():.3f}）→ {'满足' if c1 else '不满足'}（要求 ≥ +0.05 且区间在 0 以上）。")
    P(f"- (ii) LVBench 只给证据段的“本 − 别”，B2 − ovo-104：原选项顺序 {f3(dd[False])}；四种顺序相加 {f3(dd[True])} → {'满足' if c2 else '不满足'}（按原选项顺序的点估计判；两种计分" + ('方向一致' if (dd[False][0] > 0) == (dd[True][0] > 0) else '方向不一致') + '）。')
    P(f"- 结论：{'两条都满足，按写定的规则是“有用”' if (c1 and c2) else ('只满足一条 → 部分' if (c1 or c2) else '两条都不满足：按这个读法排序蒸馏没有带来提升')}。" + (f"需要说明：(ii) 的差只有 {dd[False][0]:+.0f} 题，区间 [{dd[False][1]:+.0f}, {dd[False][2]:+.0f}] 包含 0" + ('，另一种计分的方向相反' if (dd[False][0] > 0) != (dd[True][0] > 0) else '') + '；LVBench 上看不出可靠的变化，(ii) 只是点估计刚好为正。' if (c2 and dd[False][1] <= 0) else ''))
if 'A' in SC and 'B' in SC and False in RES and 'A' in RES[False] and 'B' in RES[False]:
    x, y = SC['B']['B'], SC['A']['B']; d3 = rate((x[:, 0] > x[:, 3]).astype(float) - (y[:, 0] > y[:, 3]).astype(float)); c1 = d3[0] >= 0.05 and d3[1] > 0; dd = {}
    for avg in (False, True): X = RES[avg]; dd[avg] = est((X['B']['own'] - X['B']['other']) - (X['A']['own'] - X['A']['other']))
    c2 = dd[False][0] > 0
    P(f"- (i) “WeMM 最相近的别的视频片段”那一组的胜出比例，B − A：{fd(d3)} → {'满足' if c1 else '不满足'}（要求 ≥ +0.05 且区间在 0 以上）。")
    P(f"- (ii) LVBench 只给证据段的“本 − 别”，B − A：原选项顺序 {f3(dd[False])}；四种顺序相加 {f3(dd[True])} → {'满足' if c2 else '不满足'}（按原选项顺序的点估计判；两种计分" + ('方向一致' if (dd[False][0] > 0) == (dd[True][0] > 0) else '方向不一致') + '）。')
    P(f"- 结论：{'B 有用' if (c1 and c2) else ('部分' if (c1 or c2) else '两条都不满足：按这个读法 B 没有带来提升')}。")
    if 'P104' in SC: x, y = SC['A']['B'], SC['P104']['B']; X = RES[False]; P(f"- 重训噪声的参照（A − ovo-104）：最相近的别的视频片段那一组 {fd(rate((x[:, 0] > x[:, 3]).astype(float) - (y[:, 0] > y[:, 3]).astype(float)))}；LVBench 原顺序“本 − 别” {f3(est((X['A']['own'] - X['A']['other']) - (X['P104']['own'] - X['P104']['other'])))}，四种顺序相加 {f3(est((RES[True]['A']['own'] - RES[True]['A']['other']) - (RES[True]['P104']['own'] - RES[True]['P104']['other'])))}。")
P('')
open(f'{R}/an125_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
