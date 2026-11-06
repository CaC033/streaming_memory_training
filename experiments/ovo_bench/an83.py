"""ovo-83 analysis (CPU). Prints all summary tables used in the report. Usage: python an83.py results/r83 > results/r83/an83_out.txt"""
import os, sys, json, glob, csv, math
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
D = sys.argv[1] if len(sys.argv) > 1 else 'results/r83'
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
SEL = json.load(open(f'{B}/data/qsel51.json')); VALL = SEL['videos']
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
rows, NC = [], {}
for v in VALL:
    for r in map(json.loads, open(f'{B}/results/r79/v/{v}.jsonl')):
        if r['kind'] == 'q': rows.append(r)
        else: NC[v] = r['nC']
rows.sort(key=lambda r: (VALL.index(r['video']), r['id'])); ids = np.array([r['id'] for r in rows]); n = len(ids)
y = np.array([r['gt'] for r in rows]); vid = np.array([VALL.index(r['video']) for r in rows]); fold = vid % 5
BL = np.array([r['lg']['B8192'] for r in rows], np.float64)
nrm = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)
Z = {v: np.load(f'{D}/v/{v}.npz') for v in VALL}
S = {}; info = {}
own2, own1, ctrl2, oth2, tq, tqo, psec, tiles, til, secs, nfr = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
for v in VALL:
    z = Z[v]; sec = nrm(z['sec'].astype(np.float32)); secs[v] = sec; tiles[v] = z['tiles']; til[v] = nrm(z['tile'].astype(np.float32))
    for a, i in enumerate(z['qids']):
        i = int(i); own2[i] = nrm(z['own2'][a].astype(np.float32)); own1[i] = nrm(z['own1'][a].astype(np.float32)); ctrl2[i] = nrm(z['ctrl2'][a].astype(np.float32))
        tq[i] = nrm(z['tq'][a].astype(np.float32)); tqo[i] = nrm(z['tqo'][a].astype(np.float32)); s0, s1 = z['own'][a]; psec[i] = nrm(sec[s0:s1].mean(0)); nfr[i] = tuple(z['nframes'][a])
    for a, i in enumerate(z['oth_qids']): oth2[int(i)] = nrm(z['oth2'][a].astype(np.float32))
    info[v] = json.load(open(f'{D}/v/{v}.info.json'))
    assert info[v]['smoke'] == 0, ('smoke file', v)
vecs = lambda d: np.stack([d[int(i)] for i in ids])
T = np.stack([tqo[int(i)] for i in ids])     # (n, 4, d)
def sc_of(V): return np.einsum('nd,nod->no', V, T)
SC = {'证据段（整段，2 帧/秒）': sc_of(vecs(own2)), '证据段（官方设置 1 帧/秒 ≤64 帧）': sc_of(vecs(own1)), '证据段逐秒平均': sc_of(vecs(psec)),
      '同视频别的段': sc_of(vecs(ctrl2)), '别的视频的段': sc_of(vecs(oth2))}
rng = np.random.default_rng(83)
tilavg = {v: nrm(np.stack([secs[v][a:b].mean(0) for a, b in tiles[v]])) for v in VALL}
def realistic(TV, k, mode='top', other=False):
    out = np.zeros((n, 4))
    for q, i in enumerate(ids):
        v = VALL[vid[q]]; u = VALL[(vid[q] + 1) % len(VALL)] if other else v; M = TV[u]
        if mode == 'top': j = np.argsort(-(M @ tq[int(i)]))[:k]
        else: j = rng.choice(len(M), k, replace=False)
        out[q] = (M[j] @ T[q].T).mean(0)
    return out
for k in (1, 3):
    SC[f'现实版 前 {k} 段（整段 30 秒）'] = realistic(til, k); SC[f'现实版 前 {k} 段（逐秒平均）'] = realistic(tilavg, k)
    SC[f'现实版 随机 {k} 段（同视频）'] = realistic(til, k, 'rand'); SC[f'现实版 前 {k} 段（别的视频）'] = realistic(til, k, other=True)
# where does retrieval land: rank of the tile that overlaps the evidence centre most
hit = {}
for nm, TV in (('整段', til), ('逐秒平均', tilavg)):
    h1 = h3 = 0; m = 0
    for q, i in enumerate(ids):
        v = VALL[vid[q]]; x = QALL[int(i)]; c_ = (float(x['ev_a']) + float(x['ev_b'])) / 2
        tj = [j for j, (a, b) in enumerate(tiles[v]) if a <= c_ < b]
        if not tj: continue
        m += 1; order = np.argsort(-(TV[v] @ tq[int(i)])); r_ = int(np.where(order == tj[0])[0][0]); h1 += r_ < 1; h3 += r_ < 3
    hit[nm] = (h1, h3, m, np.mean([len(tiles[v]) for v in VALL]))
HITM = {}
for k in (1, 3):
    hm = np.zeros(n, bool)
    for q, i in enumerate(ids):
        v = VALL[vid[q]]; x = QALL[int(i)]; lo_, hi_ = sorted((float(x['ev_a']), float(x['ev_b'])))
        j = np.argsort(-(til[v] @ tq[int(i)]))[:k]; hm[q] = any(tiles[v][jj][0] < hi_ + 1 and tiles[v][jj][1] > lo_ for jj in j)
    HITM[k] = hm
# ---- fusion with video 5-fold
def nll(par, Bx, Sx, yy, use_s):
    zz = par[0] * Bx + (par[1] * Sx if use_s else 0); return -(zz[np.arange(len(yy)), yy] - logsumexp(zz, 1)).sum()
def fit(Bx, Sx, yy, use_s):
    r = minimize(nll, np.array([1.0, 0.0]), args=(Bx, Sx, yy, use_s), method='L-BFGS-B', bounds=[(1e-3, 50), (-50, 50) if use_s else (0, 0)]); return r.x
def heldout(Sx, shuffle=False, seed=0):
    lp = np.zeros(n); pred = np.zeros(n, int); W = []
    r_ = np.random.default_rng(seed)
    for f in range(5):
        tr, te = fold != f, fold == f; yy = y[tr].copy()
        if shuffle: yy = r_.integers(0, 4, tr.sum())
        if Sx is None: p = fit(BL[tr], np.zeros((tr.sum(), 4)), yy, False); zz = p[0] * BL[te]
        else:
            Sc = Sx - Sx.mean(1, keepdims=True); sd = Sc[tr].std(); Sc = Sc / sd   # standardised, std from training fold
            p = fit(BL[tr], Sc[tr], yy, True); zz = p[0] * BL[te] + p[1] * Sc[te]; W.append(p[1])
        lp[te] = zz[np.arange(te.sum()), y[te]] - logsumexp(zz, 1); pred[te] = zz.argmax(1)
    return lp, (pred == y).astype(int), W
lp0, r0, _ = heldout(None)
NAN_NOTE = []; NB = 2000; BI = [rng.choice(len(VALL), len(VALL)) for _ in range(NB)]
Vq = [np.where(vid == j)[0] for j in range(len(VALL))]
def boot_mean(d, mask=None):
    m = np.ones(n, bool) if mask is None else mask; est = d[m].mean() if m.sum() else np.nan; bs = []
    for b in BI:
        ix = np.concatenate([Vq[j][m[Vq[j]]] for j in b]); bs.append(d[ix].mean() if len(ix) else np.nan)
    nv = int(np.sum(~np.isnan(bs)))
    if nv < len(bs): NAN_NOTE.append(nv)
    return est, np.nanpercentile(bs, [2.5, 97.5])
def boot_sum(d, mask=None):
    m = np.ones(n, bool) if mask is None else mask; est = d[m].sum(); bs = []
    for b in BI:
        ix = np.concatenate([Vq[j][m[Vq[j]]] for j in b]); bs.append(d[ix].sum())
    return est, np.percentile(bs, [2.5, 97.5])
fm = lambda e, ci, p=3: f'{e:+.{p}f} [{ci[0]:+.{p}f}, {ci[1]:+.{p}f}]'
fc = lambda e, ci: f'{int(e):+d} [{ci[0]:+.0f}, {ci[1]:+.0f}]'
L = []; pr = lambda s='': (L.append(s), print(s, flush=True))
pr(f'# ovo-83 summary: {n} questions, {len(VALL)} videos; baseline = Qwen fine path B8192 (r79), right {int((BL.argmax(1) == y).sum())}/{n}; held-out baseline-only log p = {lp0.mean():.3f} nat/q')
fr = np.array([nfr[int(i)] for i in ids]); pr(f'frames per evidence segment, main setting: min {fr[:,0].min()} median {np.median(fr[:,0]):.0f} max {fr[:,0].max()}; official setting: min {fr[:,1].min()} median {np.median(fr[:,1]):.0f} max {fr[:,1].max()}')
pr(f'GPU seconds per video (sum over videos): {sum(i_["total"] for i_ in info.values()):.0f} s; frame size (h, w) examples: {sorted({tuple(i_["hw"]) for i_ in info.values()})}')
pr('retrieval of the 30-s tile containing the evidence centre (question-only text query): ' + '; '.join(f'{k}: top-1 {a}/{m}, top-3 {b}/{m} (mean tiles per video {t:.0f})' for k, (a, b, m, t) in hit.items()))
pr()
pr('## Main table: answer information beyond Qwen B8192 (video 5-fold held-out)')
pr('| 条件 | WeMM 单独答对 (/314) | 融合 − 基线 奈特/题 [95%] | 融合答对 | 多答对题数 [95%] | 只融合对 / 只基线对 | 训练折 w（5 折） | 段分在选项间随机打乱 奈特/题 |')
pr('|---|---|---|---|---|---|---|---|')
RES = {}
for nm, Sx in SC.items():
    lp, rr, W = heldout(Sx); PERM = np.argsort(np.random.default_rng(7).random((n, 4)), 1); lps, _, _ = heldout(np.take_along_axis(Sx, PERM, 1)); RES[nm] = (lp, rr)
    alone = int((Sx.argmax(1) == y).sum()); g = boot_mean(lp - lp0); dc = boot_sum(rr - r0); gs = boot_mean(lps - lp0)
    pr(f'| {nm} | {alone} | {fm(*g)} | {rr.sum()} | {fc(*dc)} | {int(((rr == 1) & (r0 == 0)).sum())} / {int(((rr == 0) & (r0 == 1)).sum())} | {", ".join(f"{w:.2f}" for w in W)} | {fm(*gs)} |')
pr()
pr('## Paired comparisons (held-out log p and right counts of the two fused models)')
pr('| 比较 | 奈特/题 [95%] | 答对题数差 [95%] |'); pr('|---|---|---|')
for a, b in (('证据段（整段，2 帧/秒）', '证据段逐秒平均'), ('证据段（整段，2 帧/秒）', '同视频别的段'), ('证据段（整段，2 帧/秒）', '别的视频的段'),
             ('证据段（整段，2 帧/秒）', '证据段（官方设置 1 帧/秒 ≤64 帧）'), ('现实版 前 1 段（整段 30 秒）', '现实版 前 1 段（逐秒平均）'), ('现实版 前 3 段（整段 30 秒）', '现实版 前 3 段（逐秒平均）'),
             ('现实版 前 1 段（整段 30 秒）', '现实版 随机 1 段（同视频）'), ('现实版 前 3 段（整段 30 秒）', '现实版 随机 3 段（同视频）'), ('现实版 前 3 段（整段 30 秒）', '现实版 前 3 段（别的视频）')):
    pr(f'| {a} − {b} | {fm(*boot_mean(RES[a][0] - RES[b][0]))} | {fc(*boot_sum(RES[a][1] - RES[b][1]))} |')
pr()
# ---- splits
task = np.array([r['task'] for r in rows]); evl = np.array([abs(r['ev'][1] - r['ev'][0]) for r in rows]); vlen = np.array([NC[r['video']] for r in rows])
LONG = {'event understanding', 'reasoning', 'summarization', 'temporal grounding'}
G = {'全部': np.ones(n, bool), '跨时间类（事件理解/推理/概括/时间定位）': np.isin(task, list(LONG)), '细节类（实体识别/关键信息）': ~np.isin(task, list(LONG))}
for t in sorted(set(task), key=lambda t: -(task == t).sum()): G[f'题型 {t}'] = task == t
G.update({'证据 <16 秒（补到 16 秒）': evl < 16, '证据 16–60 秒': (evl >= 16) & (evl <= 60), '证据 60–120 秒': (evl > 60) & (evl <= 120), '证据 >120 秒（截到 120 秒）': evl > 120,
          '视频 <40 分钟': vlen < 2400, '视频 40–50 分钟': (vlen >= 2400) & (vlen < 3000), '视频 ≥50 分钟': vlen >= 3000})
pq = f'{B}/results/r65/an65_perq.csv'
if os.path.exists(pq):
    R65 = {int(r['id']): r for r in csv.DictReader(open(pq))}; tf = lambda c: np.array([R65[int(i)][c] == 'True' for i in ids])
    G['全记住对、有界错'] = tf('strict'); G['有界对、全记住错'] = tf('reverse'); G['两者都对'] = tf('bothright')
for k in (1, 3): G[f'找段前 {k} 段与证据区间有重叠'] = HITM[k]; G[f'找段前 {k} 段与证据区间无重叠'] = ~HITM[k]
for nm in ('证据段（整段，2 帧/秒）', '证据段逐秒平均', '同视频别的段', '现实版 前 1 段（整段 30 秒）', '现实版 前 3 段（整段 30 秒）', '现实版 前 3 段（逐秒平均）'):
    pr(f'## Split: {nm}（融合 − 基线；整段 − 逐秒平均 只对证据段/现实版给出）')
    pr('| 分组 | 题数 | 基线答对 | WeMM 单独答对 | 奈特/题 [95%] | 多答对题数 [95%] | 只融合对 / 只基线对 |' + (' 整段 − 逐秒平均 奈特/题 | 题数差 |' if nm in ('证据段（整段，2 帧/秒）', '现实版 前 3 段（整段 30 秒）') else ''))
    pr('|---|---|---|---|---|---|---|' + ('---|---|' if nm in ('证据段（整段，2 帧/秒）', '现实版 前 3 段（整段 30 秒）') else ''))
    lp, rr = RES[nm]; Sx = SC[nm]
    for gn, m in G.items():
        if m.sum() == 0: continue
        s = f'| {gn} | {m.sum()} | {r0[m].sum()} | {int((Sx[m].argmax(1) == y[m]).sum())} | {fm(*boot_mean(lp - lp0, m))} | {fc(*boot_sum(rr - r0, m))} | {int(((rr == 1) & (r0 == 0) & m).sum())} / {int(((rr == 0) & (r0 == 1) & m).sum())} |'
        if nm == '证据段（整段，2 帧/秒）': s += f' {fm(*boot_mean(lp - RES["证据段逐秒平均"][0], m))} | {fc(*boot_sum(rr - RES["证据段逐秒平均"][1], m))} |'
        if nm == '现实版 前 3 段（整段 30 秒）': s += f' {fm(*boot_mean(lp - RES["现实版 前 3 段（逐秒平均）"][0], m))} | {fc(*boot_sum(rr - RES["现实版 前 3 段（逐秒平均）"][1], m))} |'
        pr(s)
    pr()
pr(f'bootstrap: {NB} video resamples; group-level means with empty draws: min valid draws {min(NAN_NOTE) if NAN_NOTE else NB} over {len(NAN_NOTE)} cells')
cc = np.concatenate([Z[v]['ctrl_clear'] for v in VALL]); pr(f'same-video control: clear of evidence+30 s {int((cc == 1).sum())}, clear of widened segment only {int((cc == 0).sum())}, fallback (may overlap) {int((cc == -1).sum())}')
pr('w is in units of the training-fold std of within-question-centred segment scores; bound +-50')
# per-question csv
with open(f'{D}/an83_perq.csv', 'w', newline='') as fo:
    w = csv.writer(fo); keys = list(SC); w.writerow(['id', 'video', 'task', 'gt', 'ev_span', 'video_len', 'base_right'] + [f'alone:{k}' for k in keys] + [f'fused_right:{k}' for k in keys] + [f'dlogp:{k}' for k in keys])
    for q in range(n): w.writerow([int(ids[q]), VALL[vid[q]], task[q], int(y[q]), evl[q], vlen[q], int(r0[q])] + [int(SC[k][q].argmax() == y[q]) for k in keys] + [int(RES[k][1][q]) for k in keys] + [round(float(RES[k][0][q] - lp0[q]), 4) for k in keys])
open(f'{D}/an83_summary.md', 'w').write('\n'.join(L) + '\n')

