# ovo-27 预注册：同样存储字节下，int8 的多条目是否胜过 bf16 的少条目（第 11 轮卡片 1，2026-10-31）

写于提交之前。

## 假设（一句话）
在同样的存储字节（约 256 MiB，含量化尺度）下，把细节库 A 的条目存成 int8、多存约 1.9 倍条目，比 bf16 存一半条目答得更好；即 KV 存储该按字节而不是按条数计预算，保留分数应决定精度而不只是去留。

## 设计（一遍流，同一批问题，各读法配对）
- 脚本 ovo_bench/ovo_stream27.py（= ovo_stream6.py + --qreads 1；md5 73952975f7109af423c38b3df19ee2b8），细节库 A 设置（--cond store --score use --buckets 0），M=16384，完整 LVBench（data/lvb_full_stream.jsonl，--prompt ours --align end），问题时刻读法：
  - main：全部 16,384 预算，bf16（同 ovo-03 的 16,384 条件）。
  - top_half：按保留分取前 n_half = 8192 − 前缀 − 最近窗口 条，bf16（≈ 细节库 A 每层 8,192；存储字节 B_half）。
  - q8_eqbytes：按保留分取前 n8 = floor(n_half × 32768 / 16960) 条（约 1.93 × n_half），int8；存储字节 ≤ B_half（含 K 每 32 token 分组的逐通道 fp16 尺度、V 逐 token fp16 尺度）。
  - top_half_q8：前 n_half 条 int8（量化损失本身）。
  - q8_all：全部存储条目 int8（与 main 比：量化损失）。
  - q4_all：全部存储条目 int4；top_q4bytes：同字节的 bf16 前若干条。
  - 原有：no_store、state_reset、store_count、other_store（别的视频的存储，内容对照）。
- 量化：K 逐通道（按时间顺序每 32 个 token 一组），V 逐 token 逐头，对称 absmax，量化后再反量化（模拟），只作用于存储条目；前缀与最近窗口保持 bf16。K 为缓存里已加 RoPE 的 K。
- 预算口径：存储字节（主）；答题时读入 token 数同时报告（q8_eqbytes 约多读 1.9 倍存储条目，答题算力相应增加）。

## 主判定
- q8_eqbytes − top_half，完整 LVBench 全部题（以 main 读法存在的题为准），按视频重采样配对差（evalkit 口径）。
- 通过：≥ +1.0 且 95% CI 下界 > 0 → 卡片 1 的"字节预算"主张成立，进入三档精度（bf16 / int8 / int4 按分数分配）的流式版本。
- 不通过：卡片 1 以"同字节多存"形式关闭，记录量化损失与同字节差值。

## 次要（只报告）
1. q8_all − main、top_half_q8 − top_half：int8 量化损失（预期 |差| ≤ 0.5）。
2. q4_all − top_q4bytes（同字节，int4 对 bf16）；q4_all − main（int4 损失）。
3. top_half 与 ovo-03 细节库 A 每层 8,192（54.6，另一次运行）的差：只作合理性检查（跨运行噪声约 0.5–0.8）。
4. 分题型：聚合类（时间定位 / 总结 / 事件理解 / 推理）与细节类（实体识别 / 关键信息检索）各自的 q8_eqbytes − top_half。
5. main − other_store：16,384 条下的内容对照。

## 冒烟门（全部通过才提交正式运行）
1. 量化自检通过；2. 同一视频 --qreads 0 与 1 的 main logits 逐题完全相同；3. top_half 的 n_read = 8192；4. q8_eqbytes 的 store_bytes ≤ top_half 的 store_bytes，且多 1 条就超过；5. q8_all 与 main 预测一致率 ≥ 90%；6. 每题 11 种读法齐全。

## 已知局限（预先写明）
- top_half 是从 16,384 的流里按分数截取的前一半，不是真正 M=8192 的流：分组是逐块的、分数离窗即冻结，所以两者只在"尚未分组的待定块"上不同；跨运行的 8,192 结果作检查。
- 量化是模拟的（反量化回 bf16 再算注意力），不测真实 int8 内核的速度。
- 只有 LVBench；OVO-Bench 若主判定通过再做。
