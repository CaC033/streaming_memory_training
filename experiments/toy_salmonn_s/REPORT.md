# 视频流式 TTT：测试时写入快权重有没有用（2026-10-15）

两个模型、同一个问题：保留训练好的 TTT 分支，只改测试时是否写入快权重 W，答案会不会变。

## 1. StreamTTT-4B：Perception Test 交换 W（214 对）

目录：Spartan `InteractionMEM-TTT/experiments/toy_wswap_perception/`（`swap_run.py`，复用 `toy_streamttt_lvbench/toy_run.py`）。

- 数据：从官方 explorer 标注（data.json，blob a25b8d9d）挑出"同一问题、同一选项、答案不同"的视频对 209 对，加用户手选 5 对，共 214 对、191 个视频（10–35 s）。
- 设置：OVO 协议（2 fps、pixels 256、ctx 4096、window 96 s）。先看 A 视频全程并写入（问题本身不写），未满 1024 token 的缓冲强制提交，得到 W_A；然后清空 KV，接 30 s 公共尾段（LVBench 纪录片 aJI8XTa_DII 600–630 s）+ 同一问题，尾段冻结写入，初始 W 分别取 W0 / W_A / W_B。
- 指标：d = logit[A 答案] − logit[B 答案]；交换效应 = d(W_A) − d(W_B)。参照上限 = 直接看完整视频时 A、B 两段的 d 之差。

| | 全部 214 对 | 筛选 54 对（直接看视频两段都答对） |
|---|---|---|
| 直接看视频（信息在 KV 里） | +1.26 [0.95, 1.58] | +3.37 [2.71, 4.06] |
| 交换 W，fp32 logit | −0.0014 [−0.006, 0.004]，p=0.60 | +0.0017 [−0.007, 0.011]，p=0.94 |
| 交换 W，W 的写入量 ×4（诊断） | −0.0012，p=0.70 | +0.0024，p=0.65 |
| 交换 W，W 的写入量 ×16（诊断） | −0.0007，p=0.77 | +0.0019，p=0.78 |

W 写入后偏离 W0 约 3.2%，尾段 252/252 个 chunk 调用全部冻结。放大写入量后 logit 的波动变大（|交换效应| 中位数 0.024 → 0.038 → 0.10），但方向和视频答案无关。×4/×16 不是原论文设置，只作机制诊断。

## 2. video-SALMONN S：ELViM（论文自己的基准，207 题）

目录：Spartan `InteractionMEM-TTT/experiments/toy_salmonn_s/`（`sal_run.py`）。代码 bytedance/SALMONN 分支 video-salmonn-S（commit d7abe4bc），权重 HF tsinghua-ee/video_SALMONN_S，按 README 推理设置（1 fps、16k 记忆、w/o reading）。

- 子集：ELViM 180 个视频里随机 20 个（seed 20261015），全部 207 题，5 选 1，音频开启，每题约 48 分钟视频。
- 条件（同一模型、同一输入，只改写入规则）：C1 原样；C0 不写（ttt_base_lr=0，W 始终等于训练好的 W0，已验证 drift=0）；Cr 每 64 帧 chunk 重置 W（只保留 chunk 内写入）；Cg 关掉 TTT 分支（门控为 0）。
- 读数：首 token 的 A–E logit，与模型 greedy 输出 364/364 一致。CI 按视频聚类 bootstrap。

| 条件 | 准确率 | 95% CI |
|---|---|---|
| C1 原样（写入） | 32.4% | [26.5, 37.4] |
| C0 不写 | 34.8% | [28.6, 38.9] |
| Cr 不跨 chunk 携带 | 34.3% | [26.7, 40.2] |
| Cg 关掉 TTT 分支 | 34.8% | [29.2, 39.7] |

配对比较：C1−C0 准确率差 -2.4 个百分点（只有 C1 对 1 题，只有 C0 对 6 题，McNemar p=0.125），margin 差 +0.030 [-0.036, +0.119]，p=0.56。C0/Cr/Cg 与 C1 预测相同的比例为 92.8% / 95.7% / 92.3%。

注意：C1 的 32.4% 低于论文 Table 1/2 的 43.9%（全量 ELViM、w/o reading），差距超出本子集 CI。可能原因（均未验证）：子集组成、FA2 代替 FA3、liger/torch/transformers 版本差异、音频管线。因此结论限定为"在我们复现出的水平上"。

## 结论

1. StreamTTT：W 被写了（约 3%），但写入内容读不出来；连放大 16 倍也不带答案方向的信息。
2. video-SALMONN S：在 ELViM 上，不写、不跨 chunk 携带、甚至关掉整个 TTT 分支，准确率都和原样一样（若有差别也是原样略低）。它的 TTT 输出只以 tanh(α)≈0.096 的权重加回视觉 embedding，在推理时几乎不起作用。
3. 两篇论文都没有"保留训练好的 TTT 层、测试时停止写入"这个对照；它们报告的增益来自分开训练的模型对比，不能归因于测试时写入的记忆。
