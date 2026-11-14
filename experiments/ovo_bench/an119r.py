"""ovo-119 reference 'address by WeMM cosine, read by Qwen' (results/r119/eval/REF_{lvb,val}.jsonl from m119r.py), next to N0's five reads
(results/r119/eval/N0_*.jsonl). Counts in the original option order and order-averaged; 95% intervals by bootstrap over video clusters."""
import json, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; R = f'{B}/results/r119'; L = []; P = L.append
def load(tag, S): return [r for r in map(json.loads, open(f'{R}/eval/{tag}_{S}.jsonl')) if r['kind'] == 'q']
def right(r, w, avg):
    n = r['n_opt']
    if not avg: return int(int(np.argmax(r['lg'][f'{w}@o0'])) == r['gt'])
    s = np.zeros(n)
    for k in range(n):
        sc = r['lg'][f'{w}@o{k}']
        for p in range(n): s[(p + k) % n] += sc[p]
    return int(int(np.argmax(s)) == r['gt'])
f3 = lambda t: f'{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]'
P('# ovo-119 参照读法：用 WeMM 余弦选组、由 Qwen 读内容（an119r.py 输出；冻结读法之后加的参照，不是训练的版本）'); P('')
for S, title, ck in (('lvb', 'LVBench 314 题，合并 51 组', 'video'), ('val', '验证 209 题', 'stem')):
    Q = load('REF', S); N0 = {r['id']: r for r in load('N0', S)}; cls = sorted({r[ck] for r in Q}); cl = np.array([cls.index(r[ck]) for r in Q]); NS = len(cls); W = np.random.default_rng(119).multinomial(NS, [1 / NS] * NS, size=5000)
    def est(v): v = np.asarray(v, float); b = W @ np.bincount(cl, weights=v, minlength=NS); lo, hi = np.percentile(b, [2.5, 97.5]); return v.sum(), lo, hi
    P(f'## {title}'); P('')
    for avg in (True, False):
        c = {w: np.array([right(r, w, avg) for r in Q]) for w in ('none', 'own', 'top1', 'top3', 'top5', 'rnd1', 'rnd3', 'rnd5', 'oth1', 'oth3', 'oth5', 'evg')}; n0 = {w: sum(right(N0[r['id']], w, avg) for r in Q) for w in ('none', 'own', 'other', 'swap', 'ev')}
        P(f"### {'4 种选项顺序平均后' if avg else '原选项顺序'}"); P('')
        P(f"- N0 的五种读法（N0 评测作业）：只给问题 {n0['none']} / 本视频全部组 {n0['own']} / 另一个视频的组 {n0['other']} / 证据组被换 {n0['swap']} / 只给证据组（重新写在最前的槽位）{n0['ev']}。")
        P(f"- 本作业重算：只给问题 {c['none'].sum()}，本视频全部组 {c['own'].sum()}，只留证据所在的组（原槽位，等于选组全对时）{c['evg'].sum()}。"); P('')
        P('| 留几组 | 余弦最高的 k 组 | 本视频里随机 k 组 | 另一个视频里余弦最高的 k 组 | 最高 − 随机 [95% 区间] | 最高 − 另一个视频的最高 [95% 区间] | 最高 − 本视频全部组 [95% 区间] | 最高 − 只给问题 [95% 区间] | 最高的 k 组里含证据组的题数 |'); P('|---|---|---|---|---|---|---|---|---|')
        for k in (1, 3, 5):
            t, rn, ot = c[f'top{k}'], c[f'rnd{k}'], c[f'oth{k}']; hit = sum(int(bool(set(r['sel'][f'top{k}']) & set(r['ev_groups']))) for r in Q)
            P(f"| {k} | {t.sum()} | {rn.sum()} | {ot.sum()} | {f3(est(t - rn))} | {f3(est(t - ot))} | {f3(est(t - c['own']))} | {f3(est(t - c['none']))} | {hit} / {len(Q)} |")
        P('')
    P(f"（{len(Q)} 题，{NS} 个视频聚类；证据盖住全部组的题 {sum(int(len(r['ev_groups']) >= r['n_groups']) for r in Q)} 道，对它们任何选法都含证据组；余弦把某个证据组排在第 1 的题 {sum(int(r['rank_ev'] == 1) for r in Q)} 道。）"); P('')
open(f'{R}/an119r_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
