"""ovo-111 stage-0 table: results/r111/stage0/<target>.jsonl (validation streams, question at the stream end, section never full). Right counts per read
and budget, for all multiple-choice questions, those the blind test marks as needing the video (right < 2 of 3 orders), the whole-clip group, and by
distance from the evidence end to the question (0-2 / 2-5 / 5-10 / 10-25.5 min). Paired own - other: 95% bootstrap over streams (10,000)."""
import json, glob, sys, numpy as np
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; AD = f'{B}/' + (sys.argv[1] if len(sys.argv) > 1 else 'results/r111/stage0'); OUT = sys.argv[2] if len(sys.argv) > 2 else f'{AD}/an111z_out.md'
rows = [json.loads(l) for f in sorted(glob.glob(f'{AD}/*.jsonl')) for l in open(f)]; Q = [r for r in rows if r['kind'] == 'q']; SR = [r for r in rows if r['kind'] == 'stream']
rng = np.random.default_rng(111); vid = np.array([r['target'] for r in Q]); dist = np.array([r['dist'] for r in Q]) / 60
BUD = sorted({k.rsplit('_', 1)[1] for r in Q for k in r['lg'] if k[-1].isdigit()}, key=int)
RT = {k: np.array([float(np.argmax(r['lg'][k]) == r['gt']) for r in Q]) for k in Q[0]['lg']}
nv = np.array([r['blind'] == 0 for r in Q]); wh = np.array([r['whole'] == 1 for r in Q])
BINS = [('0–2 分钟', 0, 2), ('2–5 分钟', 2, 5), ('5–10 分钟', 5, 10), ('10–25.5 分钟', 10, 26)]
rp = np.array([r['relpos'] if r['relpos'] is not None else -1 for r in Q]); PB = [(f'{a_:.1f}–{a_ + 0.2:.1f}', a_, a_ + 0.2 + (1e-9 if a_ >= 0.8 else 0)) for a_ in (0.0, 0.2, 0.4, 0.6, 0.8)]
istg = np.array([r.get('is_target', 1) == 1 for r in Q])
G = [('全部', np.ones(len(Q), bool)), ('必须看视频', nv), ('整段类', wh), ('被问视频的题', istg), ('填充视频的题', ~istg)] + [(f'证据位置 {n}', (rp >= a_) & (rp < b_)) for n, a_, b_ in PB] + [(f'证据离提问 {n}', (dist >= a) & (dist < b)) for n, a, b in BINS]
NM = [('none', '不读片段'), ('own', '读本视频的片段'), ('other', '读别的视频的片段'), ('masked_none', '遮掉细节库、不读片段'), ('masked_own', '遮掉细节库、只读本视频'), ('masked_other', '遮掉细节库、只读别的视频')]
def boot(d, m):
    vv = sorted(set(vid[m])); ix = {v: np.where((vid == v) & m)[0] for v in vv}; e = d[m].sum()
    bs = [sum(d[ix[vv[k]]].sum() for k in rng.integers(0, len(vv), len(vv))) for _ in range(10000)]; lo, hi = np.percentile(bs, [2.5, 97.5]); return f'{e:+.0f} [{lo:+.0f}, {hi:+.0f}]'
L = []; P = L.append
P(f'## 第 0 阶段：{len(SR)} 条验证流，{len(Q)} 道选择题（答对数；括号里是准确率）'); P('')
P(f"- 流长 平均 {np.mean([s['nC'] for s in SR]) / 60:.1f} 分钟，段数 平均 {np.mean([s['nT'] for s in SR]):.1f}（最多 {max(s['nT'] for s in SR)}），每条流 {np.mean([s['pieces'] for s in SR]):.1f} 个视频片段；片段区组数 = 段数（没有合并）；证据位置 0 = 最早写入的段，1 = 提问前最后写入的段")
P(f"- 题数：必须看视频 {int(nv.sum())}，整段类 {int(wh.sum())}；证据离提问：" + '，'.join(f"{n} {int(((dist >= a) & (dist < b)).sum())}" for n, a, b in BINS))
for bud in BUD:
    P(''); P(f'### 细节库预算 {bud}（每层；片段区从同一预算里扣）'); P('')
    P('| 读法 | ' + ' | '.join(f'{g}（{int(m.sum())}）' for g, m in G) + ' |'); P('|---|' + '---|' * len(G))
    for k, nm in NM:
        a = RT[f'{k}_{bud}']; P(f'| {nm} | ' + ' | '.join(f'{int(a[m].sum())}（{100 * a[m].mean():.0f}%）' if m.any() else '—' for _, m in G) + ' |')
    a = RT['qonly']; P('| 只给问题 | ' + ' | '.join(f'{int(a[m].sum())}（{100 * a[m].mean():.0f}%）' if m.any() else '—' for _, m in G) + ' |')
    for lab, x, y in (('读本视频 − 读别的视频', 'own', 'other'), ('遮掉细节库：本视频 − 别的视频', 'masked_own', 'masked_other'), ('读本视频 − 不读片段', 'own', 'none')):
        d = RT[f'{x}_{bud}'] - RT[f'{y}_{bud}']; P(f'| {lab}（题数差，95% 按流自助） | ' + ' | '.join(boot(d, m) if m.any() else '—' for _, m in G) + ' |')
P(''); P('### 对照：ovo-110 验证集（同一投影层、LoRA B=0，单个视频 8K，结尾提问）不读片段 289/417（69%），必须看视频 129/218（59%）；遮掉细节库 本视频 204、别的视频 168（第 0 步）')
lay = SR[0]['info']; P(''); P('- 各预算下的条目数（第一条流）：' + '；'.join(f"{b}：片段区 {lay[b]['section_entries']}，每层细节库 {[x['detail_store'] for x in lay[b]['per_layer']]}，最近窗口 {lay[b]['per_layer'][0]['recent']}" for b in lay))
P(f"- GPU {sorted(set(s['gpu'] for s in SR))}，每条流平均 {np.mean([s['total'] for s in SR]):.0f} 秒")
open(OUT, 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
