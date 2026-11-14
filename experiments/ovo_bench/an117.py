"""ovo-117 summary tables (CPU). Reads results/r117/<P>_<set>_part0.jsonl for P in P1, P2, P3 (P3 rows also carry P3g = gated read).
Right = argmax of the letter scores == gt. Original order = k 0. Order-averaged = each original option's score summed over all cyclic orders
mcq(x, k), k = 0..n-1 (as an115/an116), then argmax. Intervals: 95% bootstrap over videos (LVBench 20 videos, validation 61 video clusters = the
question's own video stem), 5,000 multinomial resamples, seed 117. References aligned per question id: WeMM cosine with the evidence position
known (max over the same evidence segments used here of cos(segment, option text); own and the same partner segments as the Qwen reads;
LVBench text vectors results/r101/r83v/v, validation results/r111/text) and, for LVBench, results/r108/a108_perq.csv (30s, K: all overlapping
segments, a108's own length-paired partner); LVBench evidence frames only = results/r101/ab 'ev1'; full system of ovo-111 step 150 =
results/r113 (LVBench own / other / carved_none; validation own_2048 / other_2048 / none_2048) and ovo-113's masked store with only the true
evidence groups (masked_evown / masked_evoth / masked_none). KEY43 = results/r113/sets.json (LVBench questions whose evidence segment carries
the answer and the system did not use it). Pre-stated reading (P1, LVBench, order-averaged, own - other): >= 40 usable; <= 15 gap; between = partial."""
import json, glob, os, collections, numpy as np, pandas as pd
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r117'; SUF = os.environ.get('AN117_SUF', ''); OUT = f'{R}/an117{SUF}_out.md'; L = []; P = L.append
def boot(cl, NS, seed=117):
    W = np.random.default_rng(seed).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v):
        v = np.asarray(v, float); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
    return est
f3 = lambda t: f'{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]'
def load(tag, S_):
    rows = {}
    for f in sorted(glob.glob(f'{R}/{tag}_{S_}_part*.jsonl')):
        for l in open(f): r = json.loads(l); rows[r['id']] = r
    return rows
def right(r, key, avg):
    n = r['n_opt']
    if not avg: return float(np.argmax(r['lg'][f'{key}@o0']) == r['gt'])
    S = np.zeros(n)
    for k in range(n): sc = np.array(r['lg'][f'{key}@o{k}'], float); S += sc[[(j - k) % n for j in range(n)]]
    return float(np.argmax(S) == r['gt'])
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
KEY43 = set(json.load(open(f'{B}/results/r113/sets.json'))['KEY43'])
# ---------- references
def wemm_lvb(r):
    z = np.load(f"{B}/results/r101/r83v/v/{r['video']}.npz"); zu = np.load(f"{B}/results/r101/r83v/v/{r['other']}.npz"); qi = list(map(int, z['qids'])).index(int(r['id']))
    O = z['tqo'][qi].astype(np.float32); O = O / np.linalg.norm(O, axis=-1, keepdims=True); nr = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    So = nr(z['tile'].astype(np.float32)[r['segs']]) @ O.T; Sx = nr(zu['tile'].astype(np.float32)[r['segs_other']]) @ O.T
    return float(np.argmax(So.max(0)) == r['gt']), float(np.argmax(Sx.max(0)) == r['gt'])
VS = {s['target']: s for s in json.load(open(f'{B}/data/vmt/streams_val2.json'))}
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
WC = {}
def W_of(t):
    if t not in WC: WC[t] = np.concatenate([tiles(pc) for pc in VS[t]['pieces']])
    return WC[t]
TX = {}
def wemm_val(r):
    st = r['stem']
    if st not in TX:
        z = np.load(f'{B}/results/r111/text/{st}.npz'); off = np.concatenate([[0], np.cumsum(z['nopt'])]); TX[st] = {str(i): z['tqo'][off[j]:off[j + 1]].astype(np.float32) for j, i in enumerate(z['ids'])}
    O = TX[st][str(r['id'])]; nr = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True); O = nr(O)
    So = nr(W_of(r['video'])[r['segs']]) @ O.T; Sx = nr(W_of(r['other'])[r['segs_other']]) @ O.T
    return float(np.argmax(So.max(0)) == r['gt']), float(np.argmax(Sx.max(0)) == r['gt'])
A108 = pd.read_csv(f'{B}/results/r108/a108_perq.csv'); A108 = A108[(A108.set == 'lvb') & (A108.storage == '30s')].copy(); A108['qid'] = A108['qid'].astype(str); A108 = A108.set_index('qid')
EV1 = {}
for f in glob.glob(f'{B}/results/r101/ab/*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r['kind'] == 'q' and 'ev1' in r['lg']: EV1[r['id']] = float(np.argmax(r['lg']['ev1']) == r['gt'])
def r113(S_):
    out = {}
    for f in glob.glob(f'{B}/results/r113/{S_}/*.jsonl'):
        for l in open(f):
            r = json.loads(l)
            if r['kind'] != 'q': continue
            if r['id'] in out and r.get('is_target', 1) != 1: continue
            out[r['id']] = r
    return out
R113 = {'lvb': r113('lvb'), 'val': r113('val')}
SYS = {'lvb': [('完整系统读本视频（ovo-111 第 150 步，ovo-113 同作业）', 'own', 'other', 'carved_none'), ('遮掉细节库、只读真证据组（ovo-113 卡 3 第一步）', 'masked_evown', 'masked_evoth', 'masked_none')],
       'val': [('完整系统读本视频（ovo-111 第 150 步，2K 不删，ovo-113 同作业）', 'own_2048', 'other_2048', 'none_2048'), ('遮掉细节库、只读真证据组（ovo-113 卡 3 第一步，2K）', 'masked_evown_2048', 'masked_evoth_2048', 'masked_none_2048')]}
# ---------- checks and throughput
P('# ovo-117 汇总'); P('')
for f in sorted(glob.glob(f'{R}/checks_P?{SUF}.json')): P(f'- 作业内检查 {os.path.basename(f)}：{json.dumps(json.load(open(f)), ensure_ascii=False)}')
for f in sorted(glob.glob(f'{R}/meta_P?{SUF}_*.json')):
    m = json.load(open(f)); P(f"- {m['projs']} {m['set']}：{m['questions']} 题，{m['reads']} 次读，{m['sec']} 秒，{m['q_per_sec']} 题/秒，{m['reads_per_sec']} 读/秒，显存峰值 {m['gb_peak']} GB，GPU {m['gpu']}，证据段超过 {m['maxseg']} 段被均匀取 {m['maxseg']} 段的题 {m['truncated']}")
P('')
TAGS = [t for t in ('P1', 'P2', 'P3') if glob.glob(f'{R}/{t}{SUF}_lvb_part*.jsonl') or glob.glob(f'{R}/{t}{SUF}_val_part*.jsonl')]
NAME = {'P1': 'P1 ovo-104 描述对齐', 'P2': 'P2 ovo-107 第 200 步', 'P3': 'P3 ovo-111 第 150 步（普通读法）', 'P3g': 'P3g ovo-111 第 150 步（自己的门控读法）'}
VERD = {}
for S_, lab in (('lvb', 'LVBench（314 题，20 个视频）'), ('val', '验证（209 题，61 个视频聚类）')):
    D = {t: load(t + SUF, S_) for t in TAGS}; D = {t: d for t, d in D.items() if d}
    if not D: continue
    ids = sorted(set.intersection(*[set(d) for d in D.values()])); base = D[next(iter(D))]
    stems = sorted(set((base[i]['video'] if S_ == 'lvb' else base[i]['stem']) for i in ids)); cl = np.array([stems.index(base[i]['video'] if S_ == 'lvb' else base[i]['stem']) for i in ids]); est = boot(cl, len(stems))
    P(f'## {lab}：{len(ids)} 题'); P('')
    nev = np.array([base[i]['n_ev'] for i in ids]); nus = np.array([len(base[i]['segs']) for i in ids])
    P(f'- 证据段数：中位 {int(np.median(nev))}，平均 {nev.mean():.1f}；超过 8 段（均匀取 8 段）{int((nev > 8).sum())} 题；实际放入的段数平均 {nus.mean():.2f}'); P('')
    for avg, alab in ((False, '原选项顺序'), (True, '所有循环顺序平均后计分')):
        P(f'### {alab}'); P('')
        P('| 投影层与读法 | 只给问题 | 本段 | 别的视频的段 | 本段 − 别的段 | 本段 − 只给问题 | 只本段对 / 只别的段对 |'); P('|---|---|---|---|---|---|---|')
        none = np.array([right(base[i], 'none', avg) for i in ids])
        for t, d in D.items():
            for key in ([t] + (['P3g'] if t == 'P3' else [])):
                ro = np.array([right(d[i], f'{key}:own', avg) for i in ids]); rx = np.array([right(d[i], f'{key}:other', avg) for i in ids])
                P(f"| {NAME[key]} | {int(none.sum())} | {int(ro.sum())} | {int(rx.sum())} | {f3(est(ro - rx))} | {f3(est(ro - none))} | {int(((ro == 1) & (rx == 0)).sum())} / {int(((ro == 0) & (rx == 1)).sum())} |")
                if key == 'P1' and S_ == 'lvb' and avg: VERD['d'] = est(ro - rx); VERD['own'] = int(ro.sum()); VERD['other'] = int(rx.sum()); VERD['none'] = int(none.sum())
        P('')
    # references
    P('### 同一批题上的参照（逐题对齐）'); P('')
    P('| 参照 | 本视频 | 别的视频 | 不读 / 只给问题 | 本视频 − 别的视频 |'); P('|---|---|---|---|---|')
    wf = wemm_lvb if S_ == 'lvb' else wemm_val; W2 = np.array([wf(base[i]) for i in ids]); P(f'| WeMM 余弦，位置已知（本实验同一批证据段、同一配对） | {int(W2[:, 0].sum())} | {int(W2[:, 1].sum())} | — | {f3(est(W2[:, 0] - W2[:, 1]))} |')
    if S_ == 'lvb':
        ok = [i for i in ids if str(i) in A108.index]; ko = np.array([A108.loc[str(i), 'K_own'] if str(i) in A108.index else 0 for i in ids], float); kx = np.array([A108.loc[str(i), 'K_other'] if str(i) in A108.index else 0 for i in ids], float)
        P(f'| WeMM 余弦，位置已知（ovo-108 a108_perq.csv，30 秒段全部重叠段、ovo-108 的按长度配对；{len(ok)} 题） | {int(ko.sum())} | {int(kx.sum())} | — | {f3(est(ko - kx))} |')
        e1 = [i for i in ids if i in EV1]; P(f'| 只给证据原画面（ovo-101 ev1，{len(e1)} 题；同题只给问题 {int(sum(np.argmax(base[i]["lg"]["none@o0"]) == base[i]["gt"] for i in e1))}） | {int(sum(EV1[i] for i in e1))} | — | — | — |')
    for nm, ko_, kx_, kn_ in SYS[S_]:
        R3 = R113[S_]; ok = [i for i in ids if i in R3 and ko_ in R3[i]['lg']]
        if not ok: continue
        g = lambda i, k: float(np.argmax(R3[i]['lg'][k]) == R3[i]['gt']); m = np.array([i in ok for i in ids], float)
        vo = np.array([g(i, ko_) if i in ok else 0 for i in ids]); vx = np.array([g(i, kx_) if i in ok else 0 for i in ids]); vn = np.array([g(i, kn_) if i in ok else 0 for i in ids])
        P(f'| {nm}（{len(ok)} 题，原顺序） | {int(vo.sum())} | {int(vx.sum())} | {int(vn.sum())} | {f3(est(vo - vx))} |')
    P('')
    # by question type, order-averaged
    P('### 按题型（所有循环顺序平均；P1 与各参照）'); P('')
    P('| 题型 | 题数 | 只给问题 | P1 本段 | P1 别的段 | WeMM 位置已知 本视频 / 别的 |'); P('|---|---|---|---|---|---|')
    ty = lambda i: base[i]['task'] if S_ == 'lvb' else '/'.join(base[i]['task'].split('/')[:1])
    if 'P1' in D:
        for tname in sorted(set(ty(i) for i in ids)):
            ii = [j for j, i in enumerate(ids) if ty(i) == tname]; sel = [ids[j] for j in ii]
            P(f"| {tname} | {len(sel)} | {int(sum(right(base[i], 'none', True) for i in sel))} | {int(sum(right(D['P1'][i], 'P1:own', True) for i in sel))} | {int(sum(right(D['P1'][i], 'P1:other', True) for i in sel))} | {int(W2[ii, 0].sum())} / {int(W2[ii, 1].sum())} |")
        P('')
    if S_ == 'lvb':
        k43 = [i for i in ids if i in KEY43]; P(f'### LVBench 43 题（results/r113/sets.json KEY43：证据段里有答案、完整系统没用上；本次在题集里 {len(k43)} 题）'); P('')
        P('| 投影层与读法 | 只给问题 | 本段 | 别的视频的段 |  WeMM 位置已知 本视频 / 别的 |'); P('|---|---|---|---|---|')
        wk = {i: W2[ids.index(i)] for i in k43}
        for t, d in D.items():
            for key in ([t] + (['P3g'] if t == 'P3' else [])):
                P(f"| {NAME[key]}（换序平均） | {int(sum(right(base[i], 'none', True) for i in k43))} | {int(sum(right(d[i], f'{key}:own', True) for i in k43))} | {int(sum(right(d[i], f'{key}:other', True) for i in k43))} | {int(sum(wk[i][0] for i in k43))} / {int(sum(wk[i][1] for i in k43))} |")
        P('')
        if 'P1' in D:
            ro = np.array([right(D['P1'][i], 'P1:own', True) for i in ids]); wo = W2[:, 0]
            P(f'- P1 本段（换序平均）与 WeMM 位置已知（本视频）逐题对照：两者都对 {int(((ro == 1) & (wo == 1)).sum())}，只 WeMM 对 {int(((ro == 0) & (wo == 1)).sum())}，只 P1 对 {int(((ro == 1) & (wo == 0)).sum())}，都错 {int(((ro == 0) & (wo == 0)).sum())}'); P('')
            for lo_, hi_ in ((1, 1), (2, 3), (4, 8)):
                sel = [j for j, i in enumerate(ids) if lo_ <= len(base[i]['segs']) <= hi_]
                if sel:
                    nn = np.array([right(base[ids[j]], 'none', True) for j in sel]); o_ = np.array([right(D['P1'][ids[j]], 'P1:own', True) for j in sel]); x_ = np.array([right(D['P1'][ids[j]], 'P1:other', True) for j in sel])
                    P(f'- 放入 {lo_}–{hi_} 段的 {len(sel)} 题（P1，换序平均）：只给问题 {int(nn.sum())}，本段 {int(o_.sum())}，别的段 {int(x_.sum())}')
            P('')
if not SUF:
    P('## 批量读法（P1B/P2B/P3B，同一批读）与逐题读法的逐读比较'); P('')
    P('| 集合 | 投影层 | 读的次数 | 选的字母不同 | 字母分数最大差 | 换序平均本段 − 别的段：批量 / 逐题 |'); P('|---|---|---|---|---|---|')
    for S_ in ('lvb', 'val'):
        for t in TAGS:
            a_, b_ = load(t + 'B', S_), load(t, S_)
            if not a_ or not b_: continue
            ids = sorted(set(a_) & set(b_)); n = fl = 0; mx = 0.0
            for i in ids:
                for k in b_[i]['lg']:
                    n += 1; fl += int(np.argmax(a_[i]['lg'][k]) != np.argmax(b_[i]['lg'][k])); mx = max(mx, max(abs(p - q) for p, q in zip(a_[i]['lg'][k], b_[i]['lg'][k])))
            dB = sum(right(a_[i], f'{t}:own', True) - right(a_[i], f'{t}:other', True) for i in ids); dS = sum(right(b_[i], f'{t}:own', True) - right(b_[i], f'{t}:other', True) for i in ids)
            P(f'| {S_} | {t} | {n} | {fl} | {mx:.3f} | {dB:+.0f} / {dS:+.0f} |')
    P('')
if VERD:
    d = VERD['d']; v = '单段答题基本可用，问题在多段与完整系统' if d[0] >= 40 else ('单段答题本身就是缺口，下一步做单段答题训练' if d[0] <= 15 else '部分可用')
    P('## 事先写定的判读（P1，LVBench，换序平均，本段 − 别的段）'); P('')
    P(f"- 本段 {VERD['own']}，别的段 {VERD['other']}，只给问题 {VERD['none']}；本段 − 别的段 {f3(d)} → **{v}**（≥ 40 可用；≤ 15 缺口；之间部分可用）")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
