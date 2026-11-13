"""ovo-111 diagnosis tables for one or more checkpoints (m111t.py --mode diag -> results/r111/train/diag_<tag>/<target>.jsonl; 20 validation
streams, 250 MC). Usage: an111d.py <dir1,dir2,...> <out.md>; every table has one row block per checkpoint.
Table A: segment-path attention of the own read (nothing deleted) at the last prompt token, layers 3/7/11, per query head: evidence-group share
(groups = segments, never merged; evidence groups = ev_segs) vs uniform (n_ev / groups), best rank of an evidence group, normalised entropy.
Per layer: means over heads and questions; multiple = mean over questions of share / uniform; questions whose evidence group ranks first
(mean over the layer's 8 heads); the 5 heads with the largest |g| among layers 3/7/11 of that checkpoint.
Table B: right counts of none / own / other / mean segment / blank-input segment per budget x condition; each - none and each - own with 95%
bootstrap over streams (10,000). Table C: hard subset (question-only wrong and the no-segment read of the same budget and condition wrong;
lead's step-50 definition), right counts and own - other / own - mean / own - blank with 95% bootstrap over streams (5,000)."""
import json, glob, sys, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; DIRS = sys.argv[1].split(','); OUT = sys.argv[2]
LAY = [3, 7, 11]; FULL = [3, 7, 11, 15, 19, 23]
NM = [('none', '不读片段'), ('own', '读本视频'), ('other', '读别的视频'), ('mean', '平均段'), ('zero', '空输入段')]
def load(d):
    rows = [json.loads(l) for f in sorted(glob.glob(f'{B}/{d}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; SR = [r for r in rows if r['kind'] == 'stream']
    return dict(name=os.path.basename(d).replace('diag_', '第 ').replace('step', '') + ' 步', Q=Q, SR=SR, vid=np.array([r['target'] for r in Q]), gates=np.array(SR[0]['gates']))
CK = [load(d) for d in DIRS]
def right(c, k): return np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in c['Q']])
def boot(c, d, m, n=10000):
    rng = np.random.default_rng(111); vid = c['vid']; vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(n)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
BUD = sorted({k for r in CK[0]['Q'] for k in r['att']}, key=int)
L = []; P = L.append
P(f"## 诊断：{'、'.join(c['name'] for c in CK)}（20 条验证流，{len(CK[0]['Q'])} 道选择题；每个检查点所有读法在同一作业、同一张卡：" + '；'.join(f"{c['name']} {sorted(set(s['gpu'] for s in c['SR']))}" for c in CK) + '）'); P('')
P('### 表 A 读本视频片段时，门控片段路径（片段区内单独 softmax）在最后一个提示 token 上的注意力；不删；组 = 段（不合并），证据组 = 证据所在的段'); P('')
for bud in BUD:
    A0 = [r['att'][bud] for r in CK[0]['Q']]; uni = np.array([a['n_ev'] / a['G'] for a in A0])
    P(f'**细节库 {int(bud) // 1024}K**：每题平均 {np.mean([a["G"] for a in A0]):.1f} 组，证据组 {np.mean([a["n_ev"] for a in A0]):.2f} 个，均匀分配时证据组份额平均 {uni.mean():.3f}'); P('')
    P('| 检查点 | 层 | 证据组份额（8 个头平均） | 证据组份额 / 均匀值（倍） | 证据组最好名次（中位数） | 证据组排第一的题（8 个头平均，共 250） | 归一化熵 |'); P('|---|---|---|---|---|---|---|')
    for c in CK:
        A = [r['att'][bud] for r in c['Q']]
        for li in LAY:
            sh = np.array([a[str(li)]['share'] for a in A]); rk = np.array([a[str(li)]['rank'] for a in A]); ne = np.array([a[str(li)]['nent'] for a in A])
            P(f"| {c['name']} | {li} | {sh.mean():.3f} | {(sh / uni[:, None]).mean():.2f} | {np.median(rk):.0f} | {(rk == 1).sum(0).mean():.1f} | {ne.mean():.3f} |")
    P(''); P('| 检查点 | 门绝对值最大的 5 个头（第 3/7/11 层） | 门值 g | 证据组份额 | 倍数 | 名次中位数 | 排第一的题 | 归一化熵 |'); P('|---|---|---|---|---|---|---|---|')
    for c in CK:
        A = [r['att'][bud] for r in c['Q']]; g = c['gates']
        for _, li, h in sorted([(abs(g[FULL.index(li), h]), li, h) for li in LAY for h in range(g.shape[1])], reverse=True)[:5]:
            sh = np.array([a[str(li)]['share'][h] for a in A]); rk = np.array([a[str(li)]['rank'][h] for a in A]); ne = np.array([a[str(li)]['nent'][h] for a in A])
            P(f"| {c['name']} | 第 {li} 层头 {h} | {g[FULL.index(li), h]:+.3f} | {sh.mean():.3f} | {(sh / uni).mean():.2f} | {np.median(rk):.0f} | {int((rk == 1).sum())} | {ne.mean():.3f} |")
    P('')
P('### 表 B 换掉段内容的对照：答对数，以及减“不读片段”、减“读本视频”的题数差（95% 按流自助 10,000 次）'); P('')
P('| 检查点 | 预算 | 证据段细节 | ' + ' | '.join(nm for _, nm in NM) + ' | ' + ' | '.join(f'{nm} − 不读' for _, nm in NM[1:]) + ' | ' + ' | '.join(f'{nm} − 本视频' for _, nm in NM[2:]) + ' |'); P('|' + '---|' * (3 + len(NM) + 4 + 3))
for bud in BUD:
    for pre, nm in (('', '保留'), ('del_', '删除')):
        for c in CK:
            R_ = {k: right(c, f'{pre}{k}_{bud}') for k, _ in NM}; m = np.ones(len(c['Q']), bool)
            P(f"| {c['name']} | {int(bud) // 1024}K | {nm} | " + ' | '.join(str(int(R_[k].sum())) for k, _ in NM) + ' | ' + ' | '.join(boot(c, R_[k] - R_['none'], m) for k, _ in NM[1:]) + ' | ' + ' | '.join(boot(c, R_[k] - R_['own'], m) for k, _ in NM[2:]) + ' |')
P(''); P('### 表 C 难题子集：只给问题答错、且同一预算同一条件下不读片段也答错的题（95% 按流自助 5,000 次）'); P('')
P('| 检查点 | 预算 | 证据段细节 | 题数 | 读本视频 | 读别的视频 | 平均段 | 空输入段 | 本视频 − 别的视频 | 本视频 − 平均段 | 本视频 − 空输入段 |'); P('|---|---|---|---|---|---|---|---|---|---|---|')
for bud in BUD:
    for pre, nm in (('', '保留'), ('del_', '删除')):
        for c in CK:
            qo = right(c, 'qonly'); R_ = {k: right(c, f'{pre}{k}_{bud}') for k, _ in NM}; m = (qo == 0) & (R_['none'] == 0)
            P(f"| {c['name']} | {int(bud) // 1024}K | {nm} | {int(m.sum())} | " + ' | '.join(str(int(R_[k][m].sum())) for k in ('own', 'other', 'mean', 'zero')) + ' | ' + ' | '.join(boot(c, R_['own'] - R_[k], m, 5000) for k in ('other', 'mean', 'zero')) + ' |')
P(''); P('- ' + '；'.join(f"{c['name']}：只给问题答对 {int(right(c, 'qonly').sum())}/{len(c['Q'])}，合计 {sum(s['total'] for s in c['SR']) / 3600:.2f} GPU 小时" for c in CK))
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
