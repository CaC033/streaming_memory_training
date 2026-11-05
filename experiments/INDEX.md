# InteractionMEM-TTT 实验索引（2026-10-25）

记录按 research-records 规范组织（skill：research-records）。开工顺序：`DESIGN.md` → `SYNTHESIS.md` → 本文件 → 用代码查 `ledger.csv` → 只打开需要的那份报告。
- `DESIGN.md`：硬约束、证据链、当前方法、评判规则。
- `SYNTHESIS.md`：当前成立的结论（≤ 16 KB），每条带台账 id。
- `ledger.csv`：每个实验一行（75 行）；字段见 skill 的 references/templates.md。
- `closed.md`：已关闭的方向；`superseded.md`：被推翻或修正的结论。只追加。
- `<实验>/reports/NN_日期_<slug>.md`：单个实验的结果原文，写完冻结，更正只在末尾追加 `## 更正（日期）`。
- `tools/split_report.py`、`tools/check_records.py`：拆分大报告、检查记录（`python3 tools/check_records.py . --freeze`）。

| 实验目录 | 问了什么 | 时间 | 模型 | 状态 | 报告位置 |
|---|---|---|---|---|---|
| pilot_locomo | LoCoMo 文字对话记忆：8K 预算是否卡住、写入时特征能否分出证据 | 10-13 | Qwen3-8B 抽取 | 完成；方向已关闭 | `pilot_locomo/REPORT.md`（台账 locomo-p1） |
| toy_streamttt_lvbench | StreamTTT-4B 写入掩码：测试时写进 W 的内容有没有被用上 | 10-14 | StreamTTT-4B | 完成 | 本目录 REPORT.md（streamttt-mask） |
| toy_wswap_perception | StreamTTT-4B 在 Perception Test 上交换 W | 10-15 | StreamTTT-4B | 完成 | 与 toy_salmonn_s 共用一份报告（两处文件相同），§1（wswap） |
| toy_salmonn_s | video-SALMONN S 在 ELViM 上写 / 不写 / 关分支 | 10-15 | video-SALMONN S | 完成 | 本目录 REPORT.md §2（salmonn） |
| lvu_oracle_ecbench | EC-Bench 计数 oracle 阶梯；Qwen3.5 流式记忆缺口；Breakfast 写入信号；LVBench 按类型与 how-many | 10-16 至 10-17 | Qwen3-VL-8B、Qwen3.5-9B、Qwen3.5-35B-A3B | 完成 | `reports/`（14 份，lvu-01 至 lvu-14） |
| malow_control | MaLoW 是否用上写进 LoRA 的历史内容（OVO、LVBench） | 10-19 | MaLoW-Qwen3.5-9B | 完成 | 本目录 REPORT.md（malow-ovo、malow-novision、malow-lvb） |
| memory_splice | 有界流式记忆主线：整体记忆、细节库、分组分段、定位、循环状态、文字记忆、语义 TTT、统一 KV 方案 | 10-19 至 10-25 | Qwen3.5-9B | 进行中 | `reports/`（66 份，ms-01 至 ms-66） |
| ovo_bench | OVO-Bench 下载与核对；主流设置（对齐 DeltaS）下检验 LVBench 结论；DeltaS 复现；LVBench 主流设置主表；主流设置下的语义读法；描述分辨率检验 | 10-27 至 10-28 | Qwen3.5-9B | 进行中 | `reports/`（ovo-01 至 ovo-10） |
