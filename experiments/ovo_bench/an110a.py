"""ovo-110 attention analysis (an109.py + how much each layer's group attention changes with the question, and the last-group share).
ovo-109 analysis: attention of the last prompt token (6 full-attention layers x query heads) by source and over the section groups.
Evidence groups = groups containing a 30-s segment that overlaps the LVBench evidence time (segment start <= ev_b and end > ev_a; none -> the segment
whose centre is nearest). WeMM group = the group whose mean WeMM-2B vector (30 s, merged by the same rule as the system) has the highest cosine with
the correct option text (ovo-101/108 template, results/r101/r83v). Within-section share = group attention / section attention. Summary over layers =
mean over all 6 x heads of the per-head distributions. Paired differences: 95% bootstrap over videos (10,000)."""
import os, sys, json, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; AD = f'{B}/' + (sys.argv[1] if len(sys.argv) > 1 else 'results/r109/att'); OUT = sys.argv[2] if len(sys.argv) > 2 else f'{B}/results/r110/an110a_out.md'
rng = np.random.default_rng(110); nrm = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
Q = []
for f in sorted(glob.glob(f'{AD}/*.npz')):
    v = os.path.basename(f)[:-4]; z = np.load(f); info = json.load(open(f'{AD}/{v}.json')); w = np.load(f'{B}/results/r101/r83v/v/{v}.npz')
    tl = z['tiles']; gf, gl = z['groups_first'], z['groups_last']; G = len(gf); T = w['tile'].astype(np.float32)
    gvec = nrm(np.stack([T[gf[g]:gl[g] + 1].mean(0) for g in range(G)])); wq = {int(q): i for i, q in enumerate(w['qids'])}
    for i, q in enumerate(z['qids']):
        q = int(q); x = QALL[q]; ea, eb = float(x['ev_a']), float(x['ev_b']); hit_t = (tl[:, 0] <= eb) & (tl[:, 1] > ea)
        if not hit_t.any(): hit_t = np.zeros(len(tl), bool); hit_t[int(np.argmin(np.abs(tl.mean(1) - (ea + eb) / 2)))] = True
        eg = np.array([hit_t[gf[g]:gl[g] + 1].any() for g in range(G)])
        O = nrm(w['tqo'][wq[q]].astype(np.float32)); wg = int(np.argmax(gvec @ O[int(x['gt'])]))
        lg = info['lg'][str(q)]; gt = int(x['gt'])
        Q.append(dict(vid=v, qid=q, task=x['task'], G=G, eg=eg, wg=wg, so=z['src_own'][i], sx=z['src_other'][i], go=z['grp_own'][i], gx=z['grp_other'][i],
                      ro=int(np.argmax(lg['own']) == gt), rx=int(np.argmax(lg['other']) == gt)))
nQ = len(Q); NL, H = Q[0]['so'].shape[:2]; FULLL = json.load(open(glob.glob(f'{AD}/*.json')[0]))['full_layers']
vids = sorted({q['vid'] for q in Q}); VI = np.array([vids.index(q['vid']) for q in Q])
def boot(vals, mask=None):
    m = np.ones(nQ, bool) if mask is None else mask; vals = np.asarray(vals, float)
    s = np.array([vals[(VI == k) & m].sum() for k in range(len(vids))]); n = np.array([((VI == k) & m).sum() for k in range(len(vids))])
    bs = []
    for _ in range(10000):
        ix = rng.integers(0, len(vids), len(vids)); bs.append(s[ix].sum() / max(1, n[ix].sum()))
    lo, hi = np.percentile(bs, [2.5, 97.5]); return s.sum() / max(1, n.sum()), lo, hi
def wdist(g):   # (NL, H, G) -> within-section distribution per head
    return g / np.clip(g.sum(-1, keepdims=True), 1e-12, None)
def stats(dist, eg, wg):
    """dist (..., G) -> evidence share, uniform evidence share, evidence-best rank (1 = top), top1 is evidence, WeMM share, WeMM rank, top1 is WeMM."""
    G = dist.shape[-1]; order = np.argsort(-dist, -1); rank = np.empty_like(order); np.put_along_axis(rank, order, np.arange(1, G + 1)[None].repeat(int(np.prod(dist.shape[:-1])), 0).reshape(order.shape), -1)
    return dict(ev=dist[..., eg].sum(-1), ev_u=eg.sum() / G, ev_rank=rank[..., eg].min(-1), ev_top=eg[order[..., 0]].astype(float), w=dist[..., wg], w_u=1.0 / G, w_rank=rank[..., wg], w_top=(order[..., 0] == wg).astype(float))
L = []; P = L.append
P(f'## 表 1 最后一个提示 token 的注意力按来源（{len(vids)} 个视频，{nQ} 题；每层为该层所有查询头的平均，再在题之间平均）'); P('')
names = ['前缀', '细节库', '最近窗口', '段区', '问题本身']
for cond, key in (('本视频的段', 'so'), ('别的视频的段', 'sx')):
    P(f'### {cond}'); P(''); P('| 层 | ' + ' | '.join(names) + ' | 段区占比最高的头 |'); P('|---|' + '---|' * 6)
    A = np.stack([q[key] for q in Q])   # (nQ, NL, H, 5)
    for j in range(NL): m_ = A[:, j].mean(0); P(f'| {FULLL[j]} | ' + ' | '.join(f'{100 * m_[:, s].mean():.2f}%' for s in range(5)) + f' | 头 {int(m_[:, 3].argmax())}：{100 * m_[:, 3].max():.2f}% |')
    m_ = A.mean((0, 1, 2)); P('| 全部层 | ' + ' | '.join(f'{100 * m_[s]:.2f}%' for s in range(5)) + ' | |'); P('')
ST = {}
for cond, key in (('own', 'go'), ('other', 'gx')):
    per = [stats(wdist(q[key]), q['eg'], q['wg']) for q in Q]; summ = [stats(wdist(q[key]).mean((0, 1)), q['eg'], q['wg']) for q in Q]
    ST[cond] = (per, summ)
def tab_layers(cond, label):
    per, summ = ST[cond]
    P(f'### {label}'); P('')
    P('| 层 | 证据组占段区注意力 | 均匀水平 | 倍数 | 证据组排第一 | 证据组最好名次（平均） | WeMM 组占比 | 均匀水平 | 倍数 | WeMM 组排第一 | WeMM 组名次（平均） |'); P('|---|' + '---|' * 10)
    evu = np.mean([s['ev_u'] for s in per]); wu = np.mean([s['w_u'] for s in per])
    for j in range(NL):
        ev = np.mean([s['ev'][j].mean() for s in per]); w = np.mean([s['w'][j].mean() for s in per])
        P(f"| {FULLL[j]} | {100 * ev:.1f}% | {100 * evu:.1f}% | {ev / evu:.2f} | {100 * np.mean([s['ev_top'][j].mean() for s in per]):.1f}% | {np.mean([s['ev_rank'][j].mean() for s in per]):.1f} | {100 * w:.2f}% | {100 * wu:.2f}% | {w / wu:.2f} | {100 * np.mean([s['w_top'][j].mean() for s in per]):.1f}% | {np.mean([s['w_rank'][j].mean() for s in per]):.1f} |")
    ev = np.mean([s['ev'] for s in summ]); w = np.mean([s['w'] for s in summ])
    P(f"| 全部层头平均后 | {100 * ev:.1f}% | {100 * evu:.1f}% | {ev / evu:.2f} | {100 * np.mean([s['ev_top'] for s in summ]):.1f}% | {np.mean([s['ev_rank'] for s in summ]):.1f} | {100 * w:.2f}% | {100 * wu:.2f}% | {w / wu:.2f} | {100 * np.mean([s['w_top'] for s in summ]):.1f}% | {np.mean([s['w_rank'] for s in summ]):.1f} |")
    P(''); P(f"- 平均组数 {np.mean([q['G'] for q in Q]):.1f}；每题平均证据组数 {np.mean([q['eg'].sum() for q in Q]):.2f}；WeMM 组落在证据组里的题 {sum(int(q['eg'][q['wg']]) for q in Q)}/{nQ}；平均名次的随机水平：证据组最好名次 ≈ {np.mean([(q['G'] + 1) / (q['eg'].sum() + 1) for q in Q]):.1f}，WeMM 组 ≈ {np.mean([(q['G'] + 1) / 2 for q in Q]):.1f}"); P('')
P(''); P('## 表 2 段区内部：证据组和 WeMM 组分到的注意力（每层 = 该层各头的平均）'); P('')
tab_layers('own', '本视频的段'); tab_layers('other', '别的视频的段（同一位置的组）')
P('## 表 2b 逐头：证据组占段区注意力 / 均匀水平 的倍数（本视频的段）'); P('')
per = ST['own'][0]; evu = np.mean([s['ev_u'] for s in per]); P('| 层 | ' + ' | '.join(f'头 {h}' for h in range(H)) + ' |'); P('|---|' + '---|' * H)
for j in range(NL): P(f'| {FULLL[j]} | ' + ' | '.join(f"{np.mean([s['ev'][j, h] for s in per]) / evu:.2f}" for h in range(H)) + ' |')
P(''); P('## 表 3 本视频 vs 别的视频，同一位置（证据组的位置）分到的段区注意力（全部层头平均后，百分点，95% 按视频自助）'); P('')
evo = np.array([s['ev'] for s in ST['own'][1]]); evx = np.array([s['ev'] for s in ST['other'][1]]); wo = np.array([s['w'] for s in ST['own'][1]]); wx = np.array([s['w'] for s in ST['other'][1]])
for lab, a, b in (('证据组位置', evo, evx), ('WeMM 组位置', wo, wx)):
    m, lo, hi = boot(a - b); P(f'- {lab}：本视频 {100 * a.mean():.2f}%，别的视频 {100 * b.mean():.2f}%，差 {100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]')
cor = []
for q in Q:
    a, b = wdist(q['go']).mean((0, 1)), wdist(q['gx']).mean((0, 1)); cor.append(np.corrcoef(a, b)[0, 1])
P(f'- 同一题两种条件下段区内部各组注意力的相关系数（全部层头平均后）：平均 {np.mean(cor):.3f}，中位数 {np.median(cor):.3f}（接近 1 = 注意力跟着位置走，不跟内容）')
so = np.array([q['so'][..., 3].mean() for q in Q]); sx = np.array([q['sx'][..., 3].mean() for q in Q]); m, lo, hi = boot(so - sx)
P(f'- 段区占总注意力：本视频 {100 * so.mean():.2f}%，别的视频 {100 * sx.mean():.2f}%，差 {100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]')
P(''); P('## 表 4 按对错分组：看向证据组的注意力（全部层头平均后；倍数 = 证据组占段区注意力 / 均匀水平）'); P('')
ro = np.array([q['ro'] for q in Q]); rx = np.array([q['rx'] for q in Q]); evu_q = np.array([s['ev_u'] for s in ST['own'][1]])
P('| 题组 | 题数 | 本视频的段：证据组占比 | 倍数 | 段区占总注意力 | 别的视频的段：同位置占比 | 倍数 | 本视频 − 别的视频（百分点） |'); P('|---|---|---|---|---|---|---|---|')
for gl_, gm in (('本视频答对、别的视频答错', (ro == 1) & (rx == 0)), ('本视频答错、别的视频答对', (ro == 0) & (rx == 1)), ('都对', (ro == 1) & (rx == 1)), ('都错', (ro == 0) & (rx == 0))):
    if not gm.any(): P(f'| {gl_} | 0 | | | | | | |'); continue
    m, lo, hi = boot(evo - evx, gm)
    P(f'| {gl_} | {int(gm.sum())} | {100 * evo[gm].mean():.1f}% | {(evo[gm] / evu_q[gm]).mean():.2f} | {100 * so[gm].mean():.2f}% | {100 * evx[gm].mean():.1f}% | {(evx[gm] / evu_q[gm]).mean():.2f} | {100 * m:+.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}] |')
a_, b_ = (ro == 1) & (rx == 0), (ro == 0) & (rx == 1)
P(''); P(f'- 答对数：本视频的段 {int(ro.sum())}，别的视频的段 {int(rx.sum())}（应与本实验 LVBench 评测接近）')
P(f"- 看向证据组越多是否越容易答对（本视频的段）：证据组倍数最高的一半题答对 {ro[(evo / evu_q) >= np.median(evo / evu_q)].mean() * 100:.1f}%，最低的一半 {ro[(evo / evu_q) < np.median(evo / evu_q)].mean() * 100:.1f}%")

P(''); P('## 表 5 各层的组注意力随问题变化的程度（本视频的段；同一视频内两两题目之间，段区内部各组注意力分布的相关系数，先在头上平均；1 − 相关 越大 = 越随问题变）'); P('')
P('| 层 | 同视频不同题的相关（平均） | 1 − 相关 | 同一题 本视频 vs 别的视频 的相关 | 最后一组占段区注意力 | 均匀水平 | 倍数 |'); P('|---|---|---|---|---|---|---|')
byv = {}
for qi, q in enumerate(Q): byv.setdefault(q['vid'], []).append(qi)
for j in range(NL):
    cs = []
    for v, ix in byv.items():
        D = np.stack([wdist(Q[i]['go'])[j] for i in ix])   # (n, H, G)
        for h in range(H):
            M = np.corrcoef(D[:, h]); iu = np.triu_indices(len(ix), 1); cs.append(np.nanmean(M[iu]) if len(ix) > 1 else np.nan)
    co = np.nanmean(cs); cx = np.mean([np.mean([np.corrcoef(wdist(q['go'])[j, h], wdist(q['gx'])[j, h])[0, 1] for h in range(H)]) for q in Q])
    last = np.mean([wdist(q['go'])[j, :, -1].mean() for q in Q]); u = np.mean([1.0 / q['G'] for q in Q])
    P(f'| {FULLL[j]} | {co:.3f} | {1 - co:.3f} | {cx:.3f} | {100 * last:.2f}% | {100 * u:.2f}% | {last / u:.2f} |')
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
