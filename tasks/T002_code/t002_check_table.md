# t002 独立代码与原代码的数值对照（Spartan）

目录：`/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench/handoff_t002/`（检查脚本和输出在 `_check/`，不在压缩包里）。
GPU 作业：35226067（L40S，主检查，全部步骤约 7.4 分钟）和 35226142（排队中途取消，没有运行）。另有 35226369（L40S，约 6.3 分钟）：在同一个作业里先跑原代码、再跑独立代码，算 none_ll 和 400 组验证，用来分开"代码不同"和"跑两次本身的差别"。

结论：
- 在同一个作业里，所有 GPU 数值和原代码逐位相同：每行描述 CE、排序差值、KL、一次完整更新的投影器梯度（两种投影器）、none_ll 全部 36,823 句、400 组验证。
- train.py 前 12 步的日志与 B2 原日志（同为 L40S）完全相同。
- 跨作业的差别是原代码本身就有的：无梯度的 SDPA 读取在不同节点上不逐位一致。原代码自己重跑一次，none_ll 与存档相差最多 0.056，400 组验证每组最多相差 0.010。
- 视频编码：v0125 的 69 段 cos 最小 0.99991。这一项只和存档比过，没有在同一作业里重跑原编码器对照。

| # | 检查 | 原代码 | 独立代码 | 最大差 | 通过 |
|---|---|---|---|---|---|
| 1 | prep.py on the 151 ovo-125 streams vs results/r125/segs.json (stream, t, video, a, text, own-sentence ids) | 11647 segments | 11647 segments | 0 (identical) | ✓ |
| 2 | prep.py sents.json vs results/r125/sents.json (s, n, kind, video) | 36823 sentences | 36823 sentences | 0 (identical) | ✓ |
| 3 | B2 training list (v0150 excluded) | 11,568 segments / 150 streams | 11,568 segments / 150 streams | 0 | ✓ |
| 4 | cands.py on r125 inputs vs results/r125/cands.npz (C, T, cos, rank) | cands.npz | cands_out/cands.npz | 0 (all 4 arrays identical) | ✓ |
| 5 | tau_t | 0.061367 | 0.061367 | 0 | ✓ |
| 6 | description CE per row (16-segment batch, grad mode); r104/warm/final.pt projector | mean 1.29483 | mean 1.29483 | 0 (bitwise identical) | ✓ |
| 7 | rank delta (4 segments x 16 sentences); r104/warm/final.pt projector | mean 1.00861 | mean 1.00861 | 0 (bitwise identical) | ✓ |
| 8 | KL (4 segments, tau_s 0.25); r104/warm/final.pt projector | mean 2.83137 | mean 2.83137 | 0 (bitwise identical) | ✓ |
| 9 | loss terms (desc CE mean, KL mean) of one full update, lam 1.8; r104/warm/final.pt projector | mean 1.55154 | mean 1.55154 | 0 (bitwise identical) | ✓ |
| 10 | projector gradient of one full update (37,769,216 values); r104/warm/final.pt projector | mean -9.93708e-07, norm 18.4225 | mean -9.93708e-07 | 0 (bitwise identical), cos 1.0000000000000000 | ✓ |
| 11 | log tau_s gradient of one full update; r104/warm/final.pt projector | mean -3.97338 | mean -3.97338 | 0 (bitwise identical) | ✓ |
| 12 | description CE per row (16-segment batch, grad mode); fresh seed-104 projector | mean 2.67839 | mean 2.67839 | 0 (bitwise identical) | ✓ |
| 13 | rank delta (4 segments x 16 sentences); fresh seed-104 projector | mean 0.0859323 | mean 0.0859323 | 0 (bitwise identical) | ✓ |
| 14 | KL (4 segments, tau_s 0.25); fresh seed-104 projector | mean 1.29928 | mean 1.29928 | 0 (bitwise identical) | ✓ |
| 15 | loss terms (desc CE mean, KL mean) of one full update, lam 1.8; fresh seed-104 projector | mean 2.03248 | mean 2.03248 | 0 (bitwise identical) | ✓ |
| 16 | projector gradient of one full update (37,769,216 values); fresh seed-104 projector | mean 4.41707e-06, norm 36.5203 | mean 4.41707e-06 | 0 (bitwise identical), cos 0.9999999999999998 | ✓ |
| 17 | log tau_s gradient of one full update; fresh seed-104 projector | mean -0.246311 | mean -0.246311 | 0 (bitwise identical) | ✓ |
| 18 | train.py first 12 updates vs results/r125/B2/log.jsonl (ce, kl, top1, tau_s, g_desc, g_all, lr) | step 1: ce 2.6791, kl 1.401, g_all 48.433 | step 1: ce 2.6791, kl 1.401, g_all 48.433 | 0 for all 7 fields x 12 updates (at log precision) | ✓ |
| 19 | none_ll, all 36,823 sentences: project code vs standalone, same job 35226369 | orig_none_ll.npy (m125n loop) | none_out2/none_ll.npy | 0 (bitwise identical) | ✓ |
| 20 | none_ll vs stored results/r125/none_ll.npy (job 35130809) | stored | job 35226067 / project code in job 35226369 | standalone 0.0910683 (mean 0.00439791); project code itself 0.0561171 (mean 0.00257146); standalone job1 vs job2 0.0948067 | ✓ |
| 21 | WeMM text embedding, part 0 of 2 (18,412 sentences incl. the first 64) vs results/r125/wemm_text_part0of2.npy | stored (job 35130810) | text_out | 0 (bitwise identical), cos min 0.9999999999999998 | ✓ |
| 22 | encode_segments.py, stream v0125 (69 segments) vs results/r104/tiles/v0125.npz | stored tile (ovo-104) | tiles_out/v0125.npz | maxabs 0.00292969 (fp16), cos per segment min 0.999912 / mean 0.999929; tiles, kend identical | ✓ |
| 23 | 400-group validation check, B2 final.pt: project code vs standalone, same job 35226369 | ce_own 2.1225, ce_other 2.4708, own<other 400 | ce_own 2.1225, ce_other 2.4708, own<other 400 | 0 per group (bitwise identical) | ✓ |
| 24 | 400-group validation check vs stored results/r125/eval/B2_cap (A100, job 35132924) | ce_own 2.1227, ce_other 2.4712, own<other 400 | ce_own 2.1225, ce_other 2.4707, own<other 400 (L40S, job 35226067) | per group own 0.0124557, other 0.0124793; project code on L40S vs stored: own 0.00996161 | ✓ |
| 25 | transcode.py on 3PMwvq6VTjU (17.7 min; range-read from HF) vs data/vript/v2/3PMwvq6VTjU.mp4 | 2129 frames, 2.0 fps, 448x796 | 2129 frames, 2.0 fps, 448x796 | same file md5 (82d3bd99...), 0 pixel diff | ✓ |
| 26 | fetch_videos.py --dry_run | 485 videos, 396 zips, 106.81 GB | first zip reachable, member size matches listed bytes | - | ✓ |

每次更新耗时（train.py，L40S，batch 16，chunk 4）：第 3-12 步平均 2.053 秒；B2 原作业同样第 3-12 步为 2.059 秒（NVIDIA L40S）。
