"""ovo-111 stage-0b table: results/r111/stage0b/<target>.jsonl (m111b.py). Right counts per read and budget for all multiple-choice questions,
needs-video (blind test right < 2 of 3 orders), whole-clip, questions with >= 1 masked entry, 5 evidence-position bins and 4 distance bins.
Paired differences with 95% bootstrap over streams (10,000). Deletion statistics and the identity check against stage 0."""
import json, glob, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; AD = f'{B}/' + (sys.argv[1] if len(sys.argv) > 1 else 'results/r111/stage0b'); OUT = sys.argv[2] if len(sys.argv) > 2 else f'{AD}/an111b_out.md'
rows = [json.loads(l) for f in sorted(glob.glob(f'{AD}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; SR = [r for r in rows if r['kind'] == 'stream']
rng = np.random.default_rng(111); vid = np.array([r['target'] for r in Q]); dist = np.array([r['dist'] for r in Q]) / 60
BUD = sorted({k.rsplit('_', 1)[1] for r in Q for k in r['lg'] if k.startswith('del_none_')}, key=int)
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q]) for k in Q[0]['lg']}
nv = np.array([r['blind'] == 0 for r in Q]); wh = np.array([r['whole'] == 1 for r in Q])
BINS = [('0–2 分钟', 0, 2), ('2–5 分钟', 2, 5), ('5–10 分钟', 5, 10), ('10–25.5 分钟', 10, 26)]
rp = np.array([r['relpos'] if r['relpos'] is not None else -1 for r in Q]); PB = [(f'{a_:.1f}–{a_ + 0.2:.1f}', a_, a_ + 0.2 + (1e-9 if a_ >= 0.8 else 0)) for a_ in (0.0, 0.2, 0.4, 0.6, 0.8)]
def boot(d, m):
    vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
L = []; P = L.append
P(f'## 第 0b 阶段：删掉细节库里证据时间段（前后各放宽 1 秒）的条目；{len(SR)} 条验证流，{len(Q)} 道选择题（答对数；括号里是准确率）'); P('')
P('- 删法：提问时，3 个存细节的层里，凡是来源秒数落在证据时间段内的条目，在每个 KV 头上各自遮掉；前缀、最近窗口、片段区不动。起点同第 0 阶段（LoRA B=0）。')
P('- “不删、不读片段”用和删除读法同一种注意力计算（逐头遮罩、显式计算，只是什么都不遮），删除前后的比较都用它。')
for bud in BUD:
    D = [r['deleted'][bud] for r in Q]; tot = np.array([d['masked_total_mean_heads'] for d in D]); hasdel = tot > 0; inrec = np.array([d['evidence_in_recent'] == 1 for d in D])
    G = [('全部', np.ones(len(Q), bool)), ('必须看视频', nv), ('整段类', wh), ('有条目被删的题', hasdel)] + [(f'证据位置 {n}', (rp >= a_) & (rp < b_)) for n, a_, b_ in PB] + [(f'证据离提问 {n}', (dist >= a) & (dist < b)) for n, a, b in BINS]
    P(''); P(f'### 细节库预算 {bud}（每层；片段区从同一预算里扣）'); P('')
    lay = SR[0]['info'][bud]['per_layer']; per = np.array([d['masked_per_layer'] for d in D])
    P(f'- 删除量：每题平均删掉 {tot.mean():.1f} 条（按 KV 头平均，3 个存细节的层合计；各层 ' + '，'.join(f'第 {lay[j]["layer"]} 层 {per[:, j].mean():.1f}' for j in range(len(lay)) if lay[j]['detail_store'] > 0) +
      f'）；中位数 {np.median(tot):.1f}；一条都没删到（证据早被淘汰）的题 {int((~hasdel).sum())} 道；证据还落在最近窗口里的题 {int(inrec.sum())} 道')
    P(f'- 每层细节库条目数（第一条流）：{[x["detail_store"] for x in lay]}')
    P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in G) + ' |'); P('|---|' + '---|' * len(G))
    NM = [('qonly', '只给问题（第 0 阶段）'), (f's0_none_{bud}', '第 0 阶段 不删、不读片段'), (f'nonex_{bud}', '不删、不读片段（本次对照）'), (f'del_none_{bud}', '删证据段、不读片段'), (f'del_own_{bud}', '删证据段、读本视频的片段'), (f'del_other_{bud}', '删证据段、读别的视频的片段'),
          (f's0_own_{bud}', '第 0 阶段 不删、读本视频'), (f's0_other_{bud}', '第 0 阶段 不删、读别的视频')]
    for k, nm in NM:
        a = RT[k]; P(f'| {nm} | ' + ' | '.join(f'{int(a[m].sum())}（{100 * a[m].mean():.0f}%）' if m.any() else '—' for _, m in G) + ' |')
    for lab, x, y in (('删证据段 − 不删（都不读片段）', f'del_none_{bud}', f'nonex_{bud}'), ('删后：本视频 − 别的视频', f'del_own_{bud}', f'del_other_{bud}'), ('删后：读本视频 − 不读片段', f'del_own_{bud}', f'del_none_{bud}')):
        d = RT[x] - RT[y]; P(f'| {lab}（题数差，95% 按流自助） | ' + ' | '.join(boot(d, m) if m.any() else '—' for _, m in G) + ' |')
    g0 = {json.loads(l)['target']: json.loads(l)['gpu'] for f in glob.glob(f'{B}/results/r111/stage0/*.jsonl') for l in open(f) if '"kind": "stream"' in l}
    same = [s for s in SR if s['gpu'] == g0.get(s['target'])]; diff = [s for s in SR if s['gpu'] != g0.get(s['target'])]
    eqs = sum(s['check'][bud]['none_equal_stage0'] for s in same); ns = sum(s['check'][bud]['n'] for s in same); eqd = sum(s['check'][bud]['none_equal_stage0'] for s in diff); nd_ = sum(s['check'][bud]['n'] for s in diff)
    s0r = int(RT[f's0_none_{bud}'].sum()); s0a = int((RT[f's0_none_{bud}'] == RT[f'none_{bud}']).sum())
    eq = f'同型号 GPU 的 {len(same)} 条流 {eqs}/{ns}，换了 GPU 型号的 {len(diff)} 条流 {eqd}/{nd_}；对错与第 0 阶段一致 {s0a}/{len(Q)}（第 0 阶段答对 {s0r}）'; n_ = ''
    agree = int((RT[f'nonex_{bud}'] == RT[f'none_{bud}']).sum())
    P(''); P(f'- 核对：普通计算的“不删、不读片段”与第 0 阶段逐题字母分数完全相同：{eq}；显式计算与普通计算对错一致 {agree}/{len(Q)}，答对数 {int(RT[f"nonex_{bud}"].sum())} vs {int(RT[f"none_{bud}"].sum())}')
P(''); P(f"- GPU {sorted(set(s['gpu'] for s in SR))}，每条流平均 {np.mean([s['total'] for s in SR]):.0f} 秒，合计 {sum(s['total'] for s in SR) / 3600:.2f} GPU 小时")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
