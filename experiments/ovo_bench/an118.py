"""ovo-118 summary tables (prints everything the report copies). Inputs: results/r118/eval/<tag>_{lvb,val}.jsonl (m118.py full_eval),
<tag>_cap.json, results/r118/<arm>/log.jsonl and val.jsonl. Counts: original option order (k = 0) and order-averaged (each original option's
score averaged over the cyclic orders, as an116). 95% intervals: bootstrap over video clusters (validation: the question's video 'stem';
LVBench: the 20 videos), 5,000 multinomial draws, as an116.bootf. Shared-direction share of the projector output = a111c.py 'common'
(energy of the mean soft token / mean energy, averaged over the 8 token slots) on all segments of the 20 validation streams, CPU."""
import json, glob, os, sys, collections, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r118'; OUT = f'{R}/an118_out.md'
L = []; P = L.append
def bootf(cl, NS, seed):
    W = np.random.default_rng(seed).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v):
        v = np.asarray(v, float); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
    return est
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
def load(tag, S):
    f = f'{R}/eval/{tag}_{S}.jsonl'
    if not os.path.exists(f): return None
    return [r for r in map(json.loads, open(f)) if r['kind'] == 'q']
def right(r, w, avg):
    n = r['n_opt']
    if not avg: return int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt'])
    s = np.zeros(n)
    for k in range(n):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
TAGS = [t for t in ['step0', 'L_final', 'PL_final'] + sorted({os.path.basename(f).rsplit('_', 1)[0] for f in glob.glob(f'{R}/eval/*_step[1-9]*_*.jsonl')}) if load(t, 'lvb') or load(t, 'val')]
NAME = {'step0': '起点（ovo-104 投影层，未训练）', 'L_final': '版本 L 最后一步（投影层冻结 + 键值 LoRA）', 'PL_final': '版本 PL 最后一步（投影层 + 键值 LoRA 一起训）'}
import re as _re
nm = lambda t: NAME.get(t, (lambda m: f"版本 {m.group(1)} 第 {m.group(2)} 步（验证集上读本段最高的一步）" if m else t)(_re.match(r"(L|PL)_step(\d+)$", t)))
P('# ovo-118 汇总（an118.py 输出）'); P('')
# ---------------- training curves
P('## 1 训练过程'); P('')
for arm in ('L', 'PL'):
    f = f'{R}/{arm}/log.jsonl'
    if not os.path.exists(f): continue
    G = {}
    for r in map(json.loads, open(f)): G[r['step']] = r
    G = [G[s] for s in sorted(G)]; V = {}
    if os.path.exists(f'{R}/{arm}/val.jsonl'):
        for r in map(json.loads, open(f'{R}/{arm}/val.jsonl')): V[r['step']] = r
    bs = 16
    P(f"### 版本 {arm}：{len(G)} 次更新，每次 16 题；GPU {sorted(set(r['gpu'].replace('NVIDIA ', '') for r in G))}；作业 {sorted(set(r['job'] for r in G))}；每次更新平均 {np.mean([r['sec'] for r in G]):.2f} 秒"); P('')
    P('| 更新 | 读本段的交叉熵 | 读别的视频的段时与“只给问题”的 KL | 训练题：读本段答对率 | 读别的视频的段 | 只给问题 | 验证 209（原顺序）：读本段 | 读别的视频的段 | 只给问题 |'); P('|---|---|---|---|---|---|---|---|---|')
    if 0 in V: P(f"| 0 | – | – | – | – | – | {V[0]['own']} | {V[0]['other']} | {V[0]['none']} |")
    for a in range(0, len(G), 100):
        w = G[a:a + 100]; s = w[-1]['step']; v = V.get(s)
        P(f"| {w[0]['step']}–{s} | {np.mean([x['ce'] for x in w]):.3f} | {np.mean([x['kl'] for x in w]):.4f} | {sum(x['own'] for x in w) / (len(w) * bs):.3f} | {sum(x['other'] for x in w) / (len(w) * bs):.3f} | {sum(x['none'] for x in w) / (len(w) * bs):.3f} | "
          + (f"{v['own']} | {v['other']} | {v['none']} |" if v else '– | – | – |'))
    P('')
# ---------------- main tables
RES = {}
for S, title, ck in (('lvb', 'LVBench 314 题（20 个视频，从不参与训练）', 'video'), ('val', '验证 209 题（VideoMarathon 验证视频）', 'stem')):
    P(f"## {'2' if S == 'lvb' else '3'} {title}"); P('')
    for avg in (True, False):
        P(f"### {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P('')
        P('| 权重 | 只给问题 答对 | 读本段 答对 | 读别的视频的段 答对 | 读本段 − 读别的视频的段 [95% 区间] | 读本段 − 只给问题 [95% 区间] | 读别的视频的段 − 只给问题 [95% 区间] | 都对 / 只有读本段对 / 只有读别的段对 / 都错 |'); P('|---|---|---|---|---|---|---|---|')
        for t in TAGS:
            Q = load(t, S)
            if not Q: continue
            cls = sorted({r[ck] for r in Q}); cl = np.array([cls.index(r[ck]) for r in Q]); est = bootf(cl, len(cls), 118)
            o = np.array([right(r, 'own', avg) for r in Q]); x = np.array([right(r, 'other', avg) for r in Q]); n0 = np.array([right(r, 'none', avg) for r in Q])
            d1, d2, d3 = est(o - x), est(o - n0), est(x - n0); RES[(t, S, avg)] = dict(n=len(Q), clusters=len(cls), none=int(n0.sum()), own=int(o.sum()), other=int(x.sum()), own_other=d1, own_none=d2, other_none=d3)
            P(f"| {nm(t)} | {n0.sum()} | {o.sum()} | {x.sum()} | {f3(d1)} | {f3(d2)} | {f3(d3)} | {int((o & x).sum())} / {int((o & ~x.astype(bool)).sum())} / {int((~o.astype(bool) & x).sum())} / {int((~o.astype(bool) & ~x.astype(bool)).sum())} |")
        Q = load(TAGS[0], S) if TAGS else None
        if Q: P(''); P(f"（{len(Q)} 题，{len({r[ck] for r in Q})} 个视频聚类；证据片段数分布 {dict(sorted(collections.Counter(len(r['segs']) for r in Q).items()))}，证据超过 8 段而被均匀取 8 段的题 {sum(int(r['n_ev'] > 8) for r in Q)} 道）")
        P('')
    # training gain relative to step 0 (paired, same questions)
    Q0 = load('step0', S)
    if Q0:
        P('### 相对起点的变化（同一批题配对，4 种顺序平均）'); P(''); P('| 权重 | 读本段：训练后 − 起点 [95% 区间] | 读别的视频的段：训练后 − 起点 [95% 区间] | 读本段：起点错→训练后对 / 起点对→训练后错 |'); P('|---|---|---|---|')
        cls = sorted({r[ck] for r in Q0}); cl = np.array([cls.index(r[ck]) for r in Q0]); est = bootf(cl, len(cls), 118); o0 = np.array([right(r, 'own', True) for r in Q0]); x0 = np.array([right(r, 'other', True) for r in Q0])
        for t in TAGS:
            Q = load(t, S)
            if t == 'step0' or not Q: continue
            assert [r['id'] for r in Q] == [r['id'] for r in Q0]; o = np.array([right(r, 'own', True) for r in Q]); x = np.array([right(r, 'other', True) for r in Q])
            P(f"| {nm(t)} | {f3(est(o - o0))} | {f3(est(x - x0))} | {int((o & ~o0.astype(bool)).sum())} / {int((~o.astype(bool) & o0).sum())} |")
        P('')
    if S == 'lvb':
        P('### LVBench 按题型（4 种顺序平均；读本段 / 读别的视频的段 / 只给问题 的答对数）'); P('')
        tasks = sorted({r['task'] if isinstance(r['task'], str) else ','.join(r['task']) for r in (Q0 or [])}); P('| 权重 | ' + ' | '.join(tasks) + ' |'); P('|---|' + '---|' * len(tasks))
        if Q0: P('| 题数 | ' + ' | '.join(str(sum(1 for r in Q0 if (r['task'] if isinstance(r['task'], str) else ','.join(r['task'])) == tk)) for tk in tasks) + ' |')
        for t in TAGS:
            Q = load(t, S)
            if not Q: continue
            cell = []
            for tk in tasks:
                q = [r for r in Q if (r['task'] if isinstance(r['task'], str) else ','.join(r['task'])) == tk]; cell.append(f"{sum(right(r, 'own', True) for r in q)} / {sum(right(r, 'other', True) for r in q)} / {sum(right(r, 'none', True) for r in q)}")
            P(f'| {nm(t)} | ' + ' | '.join(cell) + ' |')
        P('')
# ---------------- step 0 against ovo-117 (same projector, read by m117.py itself), if its files exist
fs = sorted(glob.glob(f'{B}/results/r117/P1_lvb_part*.jsonl')) + sorted(glob.glob(f'{B}/results/r117/P1_val_part*.jsonl')); Q0 = {(r['set'], r['id']): r for S in ('lvb', 'val') for r in (load('step0', S) or [])}
if fs and Q0:
    nr = 0; mx = 0.0; fl = 0; nq = 0
    for f in fs:
        for r in map(json.loads, open(f)):
            if r.get('kind') != 'q' or (r['set'], r['id']) not in Q0: continue
            nq += 1; m = Q0[(r['set'], r['id'])]['lg']
            for k, v in r['lg'].items():
                k2 = k.replace('P1:', '')
                if (k.startswith('P1:') or k.startswith('none')) and k2 in m: nr += 1; mx = max(mx, max(abs(a - b) for a, b in zip(v, m[k2]))); fl += int(np.argmax(v) != np.argmax(m[k2]))
    P('## 起点与 ovo-117 的逐读对照'); P(''); P(f'- ovo-117 用同一投影层（P1）读出的 {nq} 道题、{nr} 次读：字母分数最大差 {mx:.4f}，选的选项不同的读 {fl} 次。'); P('')
# ---------------- caption check
P('## 4 描述对齐是否保持（ovo-104 验证 400 组，描述的交叉熵，越低越好）'); P(''); P('| 权重 | 写本段 | 写别的视频的段 | 本段更低的组数 / 400 |'); P('|---|---|---|---|')
ref = None
for t in TAGS:
    f = f'{R}/eval/{t}_cap.json'
    if not os.path.exists(f): continue
    c = json.load(open(f)); ref = c; P(f"| {nm(t)} | {c['ce_own']:.3f} | {c['ce_other']:.3f} | {c['own_lt_other']} |")
if ref: P(f"| ovo-104 报告的参照（results/r104/warm/val_final.npz） | {ref['ref_own']:.3f} | {ref['ref_other']:.3f} | {ref['ref_own_lt_other']} |"); P(''); P(f"（不写任何段时的描述交叉熵 {ref['ref_none']:.3f}；与 ovo-104 是同一批 400 组：{ref['same_items_as_r104']}）")
P('')
# ---------------- shared-direction share of the projector output (CPU)
try:
    import torch, torch.nn as nn, torch.nn.functional as Fn
    class Proj100(nn.Module):
        def __init__(s, scale, m=8, din=2048, hid=2048, dout=2048):
            super().__init__(); s.m = m; s.dout = dout; s.ln = nn.LayerNorm(din, elementwise_affine=False); s.l1 = nn.Linear(din, hid); s.l2 = nn.Linear(hid, m * dout); s.gain = nn.Parameter(torch.ones(dout)); s.scale = scale
        def forward(s, x):
            h = s.l2(Fn.gelu(s.l1(s.ln(x)))).view(-1, s.m, s.dout); return h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain
    KS = ('gain', 'l1.weight', 'l1.bias', 'l2.weight', 'l2.bias')
    def lp(sd, sc): p = Proj100(sc, dout=sd['gain'].shape[0]); p.load_state_dict({k: sd[k].float() for k in KS}); return p.eval()
    picks = json.load(open(f'{B}/results/r111/val_pick.json'))['targets']; SV = {s['target']: s for s in json.load(open(f'{B}/data/vmt/streams_val2.json'))}
    def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
    W = torch.from_numpy(np.concatenate([tiles(pc) for t in picks for pc in SV[t]['pieces']]))
    def common(p):
        with torch.no_grad(): A = p(W)
        mu = A.mean(0, keepdim=True); return float((mu.pow(2).sum(-1) / A.pow(2).sum(-1).mean(0)).mean())
    ck = torch.load(f'{B}/results/r104/warm/final.pt', map_location='cpu', weights_only=False); sc = float(ck['VIS_RMS'])
    P('## 5 投影层输出里“所有段共有的成分”占的能量（越高 = 各段的软 token 越像同一个向量）'); P(''); P(f'（20 条验证流的全部 {len(W)} 个片段；算法同 analysis_ovo111/mechanism_repr/a111c.py 的 common）'); P(''); P('| 投影层 | 共有成分能量占比 |'); P('|---|---|')
    P(f'| 起点 ovo-104（版本 L 的投影层冻结，始终是这个值） | {common(lp(ck, sc)):.3f} |')
    for f in sorted(glob.glob(f'{R}/PL/val_step*.pt'), key=lambda f: int(f.split('val_step')[1][:-3])):
        st = torch.load(f, map_location='cpu', weights_only=False)
        if st['step'] and 'proj' in st and (st['step'] % 200 == 0): P(f"| 版本 PL 第 {st['step']} 步 | {common(lp(st['proj'], sc)):.3f} |")
    P('')
except Exception as e: P(f'## 5 共有成分能量：未算（{type(e).__name__}: {e}）'); P('')
# ---------------- pre-stated reading
P('## 6 事先写定的读法（E/frozen_first_tests.jsonl，sha 975f2b91817c）'); P('')
for t in TAGS:
    if t == 'step0': continue
    for S, lab in (('lvb', '主指标 LVBench'), ('val', '次要 验证 209')):
        r = RES.get((t, S, True))
        if not r: continue
        d = r['own_other']; verdict = '通过（≥ +30 且区间在 0 以上）' if d[0] >= 30 and d[1] > 0 else ('没训进去（< +10）' if d[0] < 10 else '部分（+10 到 +30 之间，或 ≥ +30 但区间含 0）')
        P(f"- {nm(t)}，{lab}：读本段 − 读别的视频的段 = {f3(d)}；读本段 − 只给问题 = {f3(r['own_none'])}" + ((f" → {verdict}" if t.endswith('_final') else '（这一步是事后按验证集挑的，不是事先写定的主指标，不套用读法）') if S == 'lvb' else ''))
P('')
# ---------------- same weights evaluated again in a second job
P('## 7 同一权重换一个作业重跑（衡量作业之间的数值差异对主表的影响）'); P('')
P('| 权重 / 题集 | 作业 | 只给问题 | 读本段 | 读别的视频的段 | 读本段 − 读别的视频的段 [95% 区间] | 两次作业里“读本段”对错不同的题 | 字母分数最大差（读本段 / 读别的段 / 只给问题） |'); P('|---|---|---|---|---|---|---|---|')
for t in ('L_final', 'PL_final'):
    for S, ck in (('lvb', 'video'), ('val', 'stem')):
        Qa, Qb = load(t, S), load(t + '_rep', S)
        if not Qa or not Qb: continue
        assert [r['id'] for r in Qa] == [r['id'] for r in Qb]
        ja = [r for r in map(json.loads, open(f'{R}/eval/{t}_{S}.jsonl')) if r['kind'] == 'meta'][0]['job']; jb = [r for r in map(json.loads, open(f'{R}/eval/{t}_rep_{S}.jsonl')) if r['kind'] == 'meta'][0]['job']
        cls = sorted({r[ck] for r in Qa}); cl = np.array([cls.index(r[ck]) for r in Qa]); est = bootf(cl, len(cls), 118); row = {}
        for nmq, Q in (('a', Qa), ('b', Qb)): row[nmq] = {w: np.array([right(r, w, True) for r in Q]) for w in ('none', 'own', 'other')}
        md = {w: max(max(abs(p - q) for p, q in zip(ra['lg'][k], rb['lg'][k])) for ra, rb in zip(Qa, Qb) for k in ra['lg'] if k.startswith(w)) for w in ('own', 'other', 'none')}
        for nmq, jj in (('a', ja), ('b', jb)):
            x = row[nmq]; P(f"| {nm(t)} / {'LVBench 314' if S == 'lvb' else '验证 209'}（4 种顺序平均） | {jj} | {x['none'].sum()} | {x['own'].sum()} | {x['other'].sum()} | {f3(est(x['own'] - x['other']))} | "
                            + (f"{int((row['a']['own'] != row['b']['own']).sum())} | {md['own']:.3f} / {md['other']:.3f} / {md['none']:.3f} |" if nmq == 'b' else '– | – |'))
P('')
# ---------------- fragility of the read (m118s.py)
if os.path.exists(f'{R}/sens.json'):
    SJ = json.load(open(f'{R}/sens.json')); P('## 8 读法有多脆：片段键值改动约 1% 时字母分数移动多少'); P('')
    P(f"（同 {SJ['questions']} 道题（LVBench 10 + 验证 10），原选项顺序，逐题读；作业 {SJ['job']}。(i) 给每层片段键值加相对大小 1% 的高斯噪声，每题 5 个随机种子；(ii) 把一段一段写出的键值换成“本段和别的段放在一次前向里写出”的键值。字母分数移动 = 各字母里移动最大的那个。）"); P('')
    P('| 权重 | 读哪个段 | 20 题里答对 | (i) 加噪声：移动的平均 / 中位 / 最大 | (i) 选项变了的读 / 100 | (ii) 一次写出的键值与逐段写出的相对差 | (ii) 移动的平均 / 最大 | (ii) 选项变了的读 / 20 |'); P('|---|---|---|---|---|---|---|---|')
    for t, v in SJ['res'].items():
        for w, lab in (('own', '本段'), ('other', '别的视频的段')):
            x = v[w]; P(f"| {nm(t)} | {lab} | {x['right_of_20']} | {x['noise_shift_mean']:.3f} / {x['noise_shift_median']:.3f} / {x['noise_shift_max']:.3f} | {x['noise_choice_changed']} | {x['batchwrite_rel']:.4f} | {x['batchwrite_shift_mean']:.3f} / {x['batchwrite_shift_max']:.3f} | {x['batchwrite_choice_changed']} |")
    P('')
# ---------------- verification items
P('## 9 核对项'); P('')
if os.path.exists(f'{R}/smoke_checks.json'):
    s = json.load(open(f'{R}/smoke_checks.json')); P(f"- 冒烟（作业 {s['job']}）：训练题 {s['data']['train_questions']} 道 / {s['data']['train_videos']} 个视频，负例池 {s['data']['neg_pool_videos']} 个视频，其中属于验证集而被剔除的 {s['data']['pool_videos_removed_val']} 个；LoRA 的 B 起步最大绝对值 {s['loraB_absmax_after_reinit']}；6 次更新后 B 最大绝对值 L {s['loraB_absmax_L']:.2e} / PL {s['loraB_absmax_PL']:.2e}，投影层参数最大变化 L {s['proj_moved_L']:.1e} / PL {s['proj_moved_PL']:.1e}；显存峰值 {s['gb_PL']} GB。")
    P(f"- 冒烟里的成批读法与 ovo-117 成批读法在起点的差：{s['step0_vs_m117']['reads']} 次读，字母分数最大差 {s['step0_vs_m117']['max_letter_diff']}，选项不同 {s['step0_vs_m117']['choice_differs']} 次（没有达到“浮点误差以内”，原因见下一条）。")
if os.path.exists(f'{R}/diag_checks.json'):
    d = json.load(open(f'{R}/diag_checks.json')); k = d['kv_sections_vs_m117_write']; a = d['m117_batched_vs_m117_one_by_one']; b = d['m117_batched_vs_m117_batched_again']
    P(f"- 成批与逐题不一致的来源（20 题）：同一调用重复两次完全相同（{b['own']['identical']}/{b['own']['reads']}）；混合批里写出的片段键值与 ovo-117 逐题写出的相对差平均 {k['rel_diff_mean']:.4f}、最大 {k['rel_diff_max']:.4f}，而本段与别的视频的段的键值相对距离平均 {k['own_vs_other_rel_dist_mean']:.3f}、最小 {k['own_vs_other_rel_dist_min']:.3f}，没有一处更接近别的视频的段（{k['closer_to_other_than_own']}/{k['n'] // 2}）；"
      f"只给问题的读成批与逐题最多差 {a['none']['max_diff']}；带片段的读最多差 {a['own']['max_diff']:.3f}（读本段，选项不同 {a['own']['choice_differs']}/{a['own']['reads']}）和 {a['other']['max_diff']:.3f}（读别的段，{a['other']['choice_differs']}/{a['other']['reads']}）。")
if os.path.exists(f'{R}/gcheck.json'):
    g = json.load(open(f'{R}/gcheck.json')); e = g['eval_single_vs_m117_one_by_one']; P(f"- 本实验的逐题评测函数与 ovo-117 的逐题读法（同一作业内）：{e['questions']} 题 {e['reads']} 次读，最大差 {e['max_letter_diff']}。每次更新耗时：成批 {g['after_30_batched_updates']['sec_batched_step']} 秒，逐样本 {g['after_30_batched_updates']['sec_single_step']} 秒。")
if os.path.exists(f'{R}/gcheck_fp64.json'):
    g = json.load(open(f'{R}/gcheck_fp64.json')); P(f"- 成批训练前向的梯度与逐样本参照前向的梯度的余弦（同一批 16 题，双精度计算，作业 {g['job']}）："); P(''); P('| 参数 | 元素数 | 起点 | 成批训练 30 次更新后 | 对照：梯度与自身的余弦，单精度 / 双精度（30 次更新后） |'); P('|---|---|---|---|---|')
    for k, lab in (('proj', '投影层'), ('loraB', 'LoRA 的 B'), ('loraA', 'LoRA 的 A')):
        a, b = g['step0'][k], g['after_30_batched_updates'][k]; fa = '无定义（B=0 时 A 的梯度恰为 0）' if a['cos_fp64'] != a['cos_fp64'] else f"{a['cos_fp64']:.4f}"
        P(f"| {lab} | {a['n_elements']} | {fa} | {b['cos_fp64']:.4f} | {b['self_cos_fp32']:.4f} / {b['self_cos_fp64']:.6f} |")
    P(''); P('（results/r118/gcheck.json 里单精度算出的投影层余弦 1.004 / 1.007 大于 1，是 3,777 万个元素单精度累加的误差，不能用；以本表双精度的值为准。）')
if os.path.exists(f'{R}/vcheck.json'):
    v = json.load(open(f'{R}/vcheck.json')); P(''); P(f"- 起点、验证 209、原顺序，同一权重在不同作业里的答对数（只给问题 / 读本段 / 读别的视频的段）：评测作业 {v['count_ref_as_validate']['none@o0']} / {v['count_ref_as_validate']['own@o0']} / {v['count_ref_as_validate']['other@o0']}；作业 {v['job']} {v['count_a1']['none@o0']} / {v['count_a1']['own@o0']} / {v['count_a1']['other@o0']}；两个训练作业的第 0 步见第 1 节。")
    x = v['a1_vs_ref']; P(f"- 作业 {v['job']} 内四种做法（先验证、加载训练数据后再验证、4 种顺序全读、按版本 L 的训练设置后再验证）逐读完全相同：{v['b_vs_a1']['none@o0']['identical']}/{v['n']}、{v['b_vs_a1']['own@o0']['identical']}/{v['n']}、{v['b_vs_a1']['other@o0']['identical']}/{v['n']}（a2、a3 同样全同）。"
                         f"与评测作业相比：只给问题 完全相同 {x['none@o0']['identical']}/{v['n']}，最大差 {x['none@o0']['max_diff']}，选项不同 {x['none@o0']['choice_differs']}；读本段 {x['own@o0']['identical']}/{v['n']}，{x['own@o0']['max_diff']}，{x['own@o0']['choice_differs']}；读别的段 {x['other@o0']['identical']}/{v['n']}，{x['other@o0']['max_diff']}，{x['other@o0']['choice_differs']}。")
P('')
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
