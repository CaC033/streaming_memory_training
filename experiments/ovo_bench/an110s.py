"""ovo-110 summary of the stopped run (results/r110/train: val.jsonl, log.jsonl) -> an110s_out.md. Validation = 10 VideoMarathon validation videos,
417 multiple-choice questions, of which 218 need the video (blind test of ovo-107)."""
import json, sys, numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else '.'
V = [json.loads(l) for l in open(f'{D}/r110_val.jsonl')]; U = [json.loads(l) for l in open(f'{D}/r110_log.jsonl')]
NM = [('own', '读本视频的段'), ('other', '读别的视频的段'), ('none', '划段区不读'), ('masked_own', '遮掉细节库 读本视频的段'), ('masked_other', '遮掉细节库 读别的视频的段'), ('qonly', '只给问题')]
L = []; P = L.append
P(f"## 表 1 验证（417 道选择题 / 其中 218 道必须看视频），答对数"); P('')
P('| 读法 | ' + ' | '.join(f"第 {v['tag'][4:]} 步 全部" + ' | ' + f"第 {v['tag'][4:]} 步 必须看视频" for v in V) + ' |'); P('|---|' + '---|' * (2 * len(V)))
for k, nm in NM: P(f'| {nm} | ' + ' | '.join(f"{v['right'][k]} | {v['needs_video']['right'][k]}" for v in V) + ' |')
for v in V:
    n = v['needs_video']; P(f"- 第 {v['tag'][4:]} 步（{v['gpu']}）必须看视频的 {n['n']} 题：完整读法 只有本视频对 {n['full_own_only']} / 只有别的视频对 {n['full_other_only']}；遮掉细节库 {n['masked_own_only']} / {n['masked_other_only']}；别的视频 vs 不读 只有别的对 {n['other_only_vs_none']} / 只有不读对 {n['none_only_vs_other']}；开放题交叉熵 本视频 / 别的视频 / 不读 {v['ce_oe']['own']:.3f} / {v['ce_oe']['other']:.3f} / {v['ce_oe']['none']:.3f}")
P(''); P(f'## 表 2 训练曲线（{len(U)} 次更新，每 10 次平均）'); P('')
P('| 更新 | 问答损失 | 对照损失（只算参与对照的题） | 参与对照的题数 | LoRA 梯度范数（裁剪前） | 总梯度范数 | LoRA B 的范数（段末） |'); P('|---|---|---|---|---|---|---|')
for a in range(0, len(U), 10):
    W = U[a:a + 10]; f = lambda k: np.mean([w[k] for w in W if w.get(k) is not None])
    P(f"| {W[0]['upd']}–{W[-1]['upd']} | {f('loss_qa'):.3f} | {f('loss_contrast_on_contrast_q'):.3f} | {sum(w['n_contrast'] for w in W)} | {f('gn_lora'):.2f} | {f('gn'):.2f} | {W[-1]['lora_B_norm']:.3f} |")
lc = [w['loss_contrast_on_contrast_q'] for w in U if w.get('loss_contrast_on_contrast_q') is not None]
P(''); P(f"- 对照损失（每 10 次平均）范围 {min(np.mean(lc[i:i + 10]) for i in range(0, len(lc), 10)):.3f}–{max(np.mean(lc[i:i + 10]) for i in range(0, len(lc), 10)):.3f}；log 2 = 0.693")
P(f"- LoRA B 的范数：第 {U[0]['upd']} 次 {U[0]['lora_B_norm']:.3f}，第 {U[-1]['upd']} 次 {U[-1]['lora_B_norm']:.3f}；GPU {sorted(set(u['gpu'] for u in U))}，DeltaNet 后端 {sorted(set(u['dn'] for u in U))}")
open(f'{D}/an110s_out.md', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
