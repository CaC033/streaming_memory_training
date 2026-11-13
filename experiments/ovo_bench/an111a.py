"""ovo-111 LVBench analysis (m111e.py output, results/r111/lvb/<vid>.jsonl + <vid>.att.npz; 20 videos / 314 questions).
Table 1: right counts per read (qonly, base, carved stream without section, own, other, masked_*), paired differences own - other and
own - carved_none with 95% bootstrap over videos (10,000); the same for ovo-107 (results/r107/lvb) when present.
Table 2 (attention diagnosis): the gated segment path's own softmax over the section, last prompt token, summed per group. Evidence groups =
groups containing a 30-s segment that overlaps the LVBench evidence time (none -> the segment whose centre is nearest), as ovo-109/110.
Per head: evidence multiple = (attention on evidence groups) / (evidence groups / groups), mean over questions; for the 'other' read the same
slots are used (the other video's segments sit in this video's slots), so own ~ other means the head follows position, not content.
Rows: the 12 heads with the largest |g|, then the mean over all 48 heads; also own/other group-attention correlation and last-group share."""
import os, sys, json, glob, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; AD = f'{B}/' + (sys.argv[1] if len(sys.argv) > 1 else 'results/r111/lvb'); OUT = sys.argv[2] if len(sys.argv) > 2 else f'{B}/results/r111/an111a_out.md'
rng = np.random.default_rng(111)
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
def load(d):
    rows = [json.loads(l) for f in sorted(glob.glob(f'{d}/*.jsonl')) for l in open(f)]; return [r for r in rows if r['kind'] == 'q'], [r for r in rows if r['kind'] == 'video']
def boot(d, vid):
    vv = sorted(set(vid)); ix = {v: np.where(vid == v)[0] for v in vv}; e = d.sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
L = []; P = L.append
Q, VR = load(AD); vid = np.array([r['video'] for r in Q]); RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q]) for k in Q[0]['lg']}
P(f'## 表 1 LVBench（{len(VR)} 个视频，{len(Q)} 题；结尾提问，片段区合并到最多 51 组）答对数'); P('')
NM = [('qonly', '只给问题'), ('base', '底座（不划片段预算）'), ('carved_none', '划出片段预算、不读片段'), ('own', '读本视频的片段'), ('other', '读别的视频的片段'), ('masked_none', '遮掉细节库、不读片段'), ('masked_own', '遮掉细节库、读本视频'), ('masked_other', '遮掉细节库、读别的视频')]
D7 = f'{B}/results/r107/lvb'; Q7 = load(D7)[0] if os.path.isdir(D7) else []
R7 = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q7]) for k in (Q7[0]['lg'] if Q7 else {})}; vid7 = np.array([r['video'] for r in Q7])
P('| 读法 | ovo-111 第 150 步 | ovo-107 |'); P('|---|---|---|')
for k, nm in NM: P(f"| {nm} | {int(RT[k].sum())} | {int(R7[k].sum()) if k in R7 else '—'} |")
for lab, a, b in (('读本视频 − 读别的视频', 'own', 'other'), ('遮掉细节库：本视频 − 别的视频', 'masked_own', 'masked_other'), ('读本视频 − 不读片段', 'own', 'carved_none')):
    P(f"| {lab}（题数差，95% 按视频自助） | {boot(RT[a] - RT[b], vid)} | {boot(R7[a] - R7[b], vid7) if a in R7 and b in R7 else '—'} |")
n_, o_ = RT['carved_none'], RT['own']; P(''); P(f'- 不读片段答对、读了本视频片段答错 {int(((n_ == 1) & (o_ == 0)).sum())} 题；不读片段答错、读了才答对 {int(((n_ == 0) & (o_ == 1)).sum())} 题')
# ---- attention diagnosis
A = []
for f in sorted(glob.glob(f'{AD}/*.att.npz')):
    z = np.load(f); tl = z['tiles']; gf, gl = z['groups_first'], z['groups_last']; G = len(gf)
    for i, q in enumerate(z['qids']):
        x = QALL[int(q)]; ea, eb = float(x['ev_a']), float(x['ev_b']); hit = (tl[:, 0] <= eb) & (tl[:, 1] > ea)
        if not hit.any(): hit = np.zeros(len(tl), bool); hit[int(np.argmin(np.abs(tl.mean(1) - (ea + eb) / 2)))] = True
        eg = np.array([hit[gf[g]:gl[g] + 1].any() for g in range(G)]); A.append(dict(go=z['grp_own'][i], gx=z['grp_other'][i], eg=eg, G=G))
    gates = z['gates']; FL = list(z['full_layers'])
NL, H = gates.shape
def mult(key):
    return np.mean([q[key][..., q['eg']].sum(-1) / (q['eg'].sum() / q['G']) for q in A], 0)   # (NL, H)
mo, mx = mult('go'), mult('gx')
corr = np.mean([[[np.corrcoef(q['go'][l, h], q['gx'][l, h])[0, 1] if q['G'] > 1 else np.nan for h in range(H)] for l in range(NL)] for q in A], 0)
last = np.mean([q['go'][..., -1] for q in A], 0); unif_last = np.mean([1.0 / q['G'] for q in A])
P(''); P(f'## 表 2 门控片段路径的注意力（最后一个提示 token，在片段区内部单独 softmax）：证据组拿到的是平均的几倍（{len(A)} 题）'); P('')
P('- 证据组 = 含有与 LVBench 证据时间重叠的 30 秒段的组；平均倍数 = 证据组注意力 / (证据组数 / 组数)，题之间平均。读别的视频时片段放在同样的槽位，所以“本视频 ≈ 别的视频”说明这个头按位置看，不按内容看。')
P(f'- 每题平均 {np.mean([q["G"] for q in A]):.1f} 组，证据组平均 {np.mean([q["eg"].sum() for q in A]):.1f} 个')
P(''); P('| 层 | 头 | 门值 g | 证据组倍数（读本视频） | 证据组倍数（读别的视频） | 本视频与别的视频组注意力的相关 | 最后一组占比（均匀时 ' + f'{unif_last:.3f}）|'); P('|---|---|---|---|---|---|---|')
order = np.argsort(-np.abs(gates).ravel())[:12]
for o in order:
    l, h = divmod(int(o), H); P(f'| {FL[l]} | {h} | {gates[l, h]:+.3f} | {mo[l, h]:.2f} | {mx[l, h]:.2f} | {corr[l, h]:.3f} | {last[l, h]:.3f} |')
w = np.abs(gates) / np.abs(gates).sum()
P(f'| 全部 48 个头平均 | — | — | {mo.mean():.2f} | {mx.mean():.2f} | {np.nanmean(corr):.3f} | {last.mean():.3f} |')
P(f'| 按 abs(g) 加权平均 | — | — | {(mo * w).sum():.2f} | {(mx * w).sum():.2f} | {np.nansum(corr * w):.3f} | {(last * w).sum():.3f} |')
P(''); P(f"- GPU {sorted(set(v['gpu'] for v in VR))}，每个视频平均 {np.mean([v['total'] for v in VR]):.0f} 秒，合计 {sum(v['total'] for v in VR) / 3600:.2f} GPU 小时；门为 0 时片段读法等于不读片段的检查：{[v['smoke'].get('gate_zero_own_equals_carved_none') for v in VR][:1]}")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
