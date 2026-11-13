"""ovo-111 validation table for one checkpoint: results/r111/train/val_<tag>/<target>.jsonl (m111t.py --mode val; 20 validation streams of
streams_val2.json, question at the stream end, section never merged). Per detail budget and condition (nothing deleted / evidence span +- 1 s of
the detail store deleted per layer and KV head): right counts of no segments / own video's segments / other video's segments, paired differences
with 95% bootstrap over streams (10,000), and two counts per condition: right without segments but wrong with own segments; wrong without
segments but right with own segments. Groups: all, needs-video (blind test right < 2 of 3 orders), whole-clip, asked video = target / filler,
5 evidence-position bins, 4 distance bins. Gate values per layer and query head from gates.json.
Usage: an111v.py <dir> [<out.md>]   or   an111v.py --traj <dir1,dir2,...> <out.md> (all-question counts per checkpoint)."""
import json, glob, sys, os, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
def load(d):
    rows = [json.loads(l) for f in sorted(glob.glob(f'{B}/{d}/*.jsonl')) for l in open(f)]; return [r for r in rows if r['kind'] == 'q'], [r for r in rows if r['kind'] == 'stream']
def right(Q, k): return np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q])
if sys.argv[1] == '--traj':
    L = ['| 检查点 | 预算 | 情况 | 不读片段 | 读本视频 | 读别的视频 | 本视频 − 别的视频 | 不读对、读了错 | 读了才对 |', '|---|---|---|---|---|---|---|---|---|']
    for d in sys.argv[2].split(','):
        Q, SR = load(d)
        for bud in sorted({k.rsplit('_', 1)[1] for k in Q[0]['lg'] if k.startswith('own_')}, key=int):
            for pre, nm in (('', '不删'), ('del_', '删证据段')):
                n_, o_, x_ = right(Q, f'{pre}none_{bud}'), right(Q, f'{pre}own_{bud}'), right(Q, f'{pre}other_{bud}')
                L.append(f'| {os.path.basename(d)} | {bud} | {nm} | {int(n_.sum())} | {int(o_.sum())} | {int(x_.sum())} | {int((o_ - x_).sum()):+d} | {int(((n_ == 1) & (o_ == 0)).sum())} | {int(((n_ == 0) & (o_ == 1)).sum())} |')
    open(sys.argv[3], 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); sys.exit(0)
AD = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else f'{B}/{AD}/an111v_out.md'
Q, SR = load(AD); rng = np.random.default_rng(111); vid = np.array([r['target'] for r in Q]); dist = np.array([r['dist'] for r in Q]) / 60
BUD = sorted({k.rsplit('_', 1)[1] for k in Q[0]['lg'] if k.startswith('own_')}, key=int)
nv = np.array([r['blind'] == 0 for r in Q]); wh = np.array([r['whole'] == 1 for r in Q]); istg = np.array([r.get('is_target', 1) == 1 for r in Q])
BINS = [('0–2 分钟', 0, 2), ('2–5 分钟', 2, 5), ('5–10 分钟', 5, 10), ('10–25.5 分钟', 10, 26)]
rp = np.array([r['relpos'] if r['relpos'] is not None else -1 for r in Q]); PB = [(f'{a_:.1f}–{a_ + 0.2:.1f}', a_, a_ + 0.2 + (1e-9 if a_ >= 0.8 else 0)) for a_ in (0.0, 0.2, 0.4, 0.6, 0.8)]
G = [('全部', np.ones(len(Q), bool)), ('必须看视频', nv), ('整段类', wh), ('被问的是主视频', istg), ('被问的是填充视频', ~istg)] + [(f'证据位置 {n}', (rp >= a_) & (rp < b_)) for n, a_, b_ in PB] + [(f'证据离提问 {n}', (dist >= a) & (dist < b)) for n, a, b in BINS]
def boot(d, m):
    vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
L = []; P = L.append; ck = SR[0].get('ckpt')
P(f'## 验证：{os.path.basename(AD)}（{ck}）；{len(SR)} 条验证流，{len(Q)} 道选择题（答对数；括号里是准确率）'); P('')
P('- 片段区组数 = 段数（不合并）；证据位置 0 = 最早写入的段，1 = 提问前最后写入的段；“删证据段” = 细节库里证据时间段前后各 1 秒的条目在每个 (层, KV 头) 上遮掉')
qo = right(Q, 'qonly'); P(f'- 只给问题：' + '，'.join(f'{g} {int(qo[m].sum())}/{int(m.sum())}' for g, m in G[:5]))
for bud in BUD:
    for pre, nm in (('', '不删'), ('del_', '删证据段')):
        P(''); P(f'### 细节库预算 {bud}，{nm}'); P('')
        P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in G) + ' |'); P('|---|' + '---|' * len(G))
        n_, o_, x_ = right(Q, f'{pre}none_{bud}'), right(Q, f'{pre}own_{bud}'), right(Q, f'{pre}other_{bud}')
        for a, lab in ((n_, '不读片段'), (o_, '读本视频的片段'), (x_, '读别的视频的片段')):
            P(f'| {lab} | ' + ' | '.join(f'{int(a[m].sum())}（{100 * a[m].mean():.0f}%）' if m.any() else '—' for _, m in G) + ' |')
        for lab, d in (('本视频 − 别的视频', o_ - x_), ('读本视频 − 不读片段', o_ - n_)):
            P(f'| {lab}（题数差，95% 按流自助） | ' + ' | '.join(boot(d, m) if m.any() else '—' for _, m in G) + ' |')
        P('| 不读片段答对、读了本视频片段答错 | ' + ' | '.join(str(int(((n_ == 1) & (o_ == 0))[m].sum())) if m.any() else '—' for _, m in G) + ' |')
        P('| 不读片段答错、读了本视频片段才答对 | ' + ' | '.join(str(int(((n_ == 0) & (o_ == 1))[m].sum())) if m.any() else '—' for _, m in G) + ' |')
    D = [r['deleted'][bud]['masked_total_mean_heads'] for r in Q if r.get('deleted') and bud in r['deleted']]
    if D: P(''); P(f'- 预算 {bud} 删除量：每题平均 {np.mean(D):.1f} 条（3 个存细节的层合计、按 KV 头平均），一条都没删到的题 {int(sum(x == 0 for x in D))} 道')
# hard subset (lead's definition, step-50 table edc5aee6): question-only read wrong AND the no-segment read of the same budget and condition wrong;
# own vs other right counts, difference with 95% bootstrap over streams (5,000), mean letter-normalised log-prob of the correct letter own - other
def lpg(k): return np.array([float(np.array(r['lg'][k]) [r['gt']] - np.log(np.exp(np.array(r['lg'][k]) - max(r['lg'][k])).sum()) - max(r['lg'][k])) for r in Q])
def boot5(d, m):
    r5 = np.random.default_rng(111); vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in r5.integers(0, len(vv), len(vv))) for _ in range(5000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
P(''); P('### 难题子集：只给问题答错、且同一预算同一条件下不读片段也答错的题（读本视频 vs 读别的视频的片段）'); P('')
P('| 细节库预算 | 证据段细节 | 题数 | 读本视频答对 | 读别的视频答对 | 本视频 − 别的视频 [95%，按流自助 5000 次] | 正确字母对数概率均值 本视频 − 别的视频（子集 / 全部 250） |'); P('|---|---|---|---|---|---|---|')
for bud in BUD:
    for pre, nm in (('', '保留'), ('del_', '删除')):
        n_, o_, x_ = right(Q, f'{pre}none_{bud}'), right(Q, f'{pre}own_{bud}'), right(Q, f'{pre}other_{bud}'); m = (qo == 0) & (n_ == 0)
        dl = lpg(f'{pre}own_{bud}') - lpg(f'{pre}other_{bud}')
        P(f'| {int(bud) // 1024}K | {nm} | {int(m.sum())} | {int(o_[m].sum())} | {int(x_[m].sum())} | {boot5(o_ - x_, m)} | {dl[m].mean():.3f} / {dl.mean():.3f} |')
gf = f'{B}/{AD}/gates.json'
if os.path.exists(gf):
    g = json.load(open(gf)); P(''); P('### 门值（每层 8 个查询头）'); P(''); P('| 层 | ' + ' | '.join(f'头 {h}' for h in range(len(g['gates'][0]))) + ' | 绝对值最大 |'); P('|---|' + '---|' * (len(g['gates'][0]) + 1))
    for li, row in zip(g['layers'], g['gates']): P(f'| {li} | ' + ' | '.join(f'{v:+.4f}' for v in row) + f' | {max(abs(v) for v in row):.4f} |')
P(''); P(f"- GPU {sorted(set(s['gpu'] for s in SR))}，每条流平均 {np.mean([s['total'] for s in SR]):.0f} 秒，合计 {sum(s['total'] for s in SR) / 3600:.2f} GPU 小时")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
