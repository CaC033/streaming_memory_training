# lvu_oracle_ecbench — oracle ladder for question-conditioned segment aggregation：报告目录

本目录的实验报告已按 research-records 规范拆成每个实验一个文件，放在 `reports/`，写完即冻结，更正只能在文件末尾追加。
原来的整份报告备份在 `reports/_legacy_REPORT_2026-10-25.md`（只作存档，不要再往里写）。新实验写成新的 `reports/NN_日期_<slug>.md`，并在 `../ledger.csv` 追加一行。

| 台账 id | 日期 | 报告 | 内容 | 判定 |
|---|---|---|---|---|
| lvu-01 | 2026-10-16 | [01_2026-10-16_toy_v1_v2.md](reports/01_2026-10-16_toy_v1_v2.md) | 玩具实验：oracle证据片段下的计数及多种聚合方式(第1/2版) | infra |
| lvu-02 | 2026-10-16 | [02_2026-10-16_pilot_v3.md](reports/02_2026-10-16_pilot_v3.md) | 试点第3版：22题oracle片段计数与按问题注意力保留10%视觉token | superseded |
| lvu-03 | 2026-10-16 | [03_2026-10-16_c4_kv_pilot.md](reports/03_2026-10-16_c4_kv_pilot.md) | 逐段独立编码KV后拼接(按问题或通用提示)再计数 | negative |
| lvu-04 | 2026-10-16 | [04_2026-10-16_non_oracle_pilot.md](reports/04_2026-10-16_non_oracle_pilot.md) | 非oracle试点：逐段是/否判断相关性后选片段计数 | superseded |
| lvu-05 | 2026-10-16 | [05_2026-10-16_qwen3_5_35b_a3b_non_oracle_pipeline.md](reports/05_2026-10-16_qwen3_5_35b_a3b_non_oracle_pipeline.md) | 用Qwen3.5-35B-A3B重跑非oracle片段选择流程 | diagnostic |
| lvu-06 | 2026-10-16 | [06_2026-10-16_oracle_ablations_and_non_oracle_pipeline_on.md](reports/06_2026-10-16_oracle_ablations_and_non_oracle_pipeline_on.md) | 三个模型(8B/9B/35B)上的oracle消融与非oracle流程 | diagnostic |
| lvu-07 | 2026-10-17 | [07_2026-10-17_full_326_counting_questions_qwen3_5_9b.md](reports/07_2026-10-17_full_326_counting_questions_qwen3_5_9b.md) | 全部326道EC-Bench计数题上的oracle与非oracle对比(9B) | diagnostic |
| lvu-08 | 2026-10-17 | [08_2026-10-17_streaming_memory_check_on_qwen3_5_9b.md](reports/08_2026-10-17_streaming_memory_check_on_qwen3_5_9b.md) | 流式记忆检查：全历史、近期KV、仅近期、仅证据对比(玩具) | diagnostic |
| lvu-09 | 2026-10-17 | [09_2026-10-17_breakfast_does_the_gated_deltanet_write_signal.md](reports/09_2026-10-17_breakfast_does_the_gated_deltanet_write_signal.md) | 门控DeltaNet写入信号能否区分动作变化与背景 | diagnostic |
| lvu-10 | 2026-10-17 | [10_2026-10-17_breakfast_interleaving_does_interrupting_one_activity_with.md](reports/10_2026-10-17_breakfast_interleaving_does_interrupting_one_activity_with.md) | Breakfast两段活动交错：打断是否损害9B模型 | diagnostic |
| lvu-11 | 2026-10-17 | [11_2026-10-17_lvbench_by_question_type_on_the_76.md](reports/11_2026-10-17_lvbench_by_question_type_on_the_76.md) | LVBench离线768帧标准设置下按题型分析(9B) | diagnostic |
| lvu-12 | 2026-10-17 | [12_2026-10-17_lvbench_how_many_questions_does_zooming_into.md](reports/12_2026-10-17_lvbench_how_many_questions_does_zooming_into.md) | LVBench“多少”题：放大到标注证据区间能否修复局部计数 | diagnostic |
| lvu-13 | 2026-10-17 | [13_2026-10-17_lvbench_how_many_with_evidence_30_s.md](reports/13_2026-10-17_lvbench_how_many_with_evidence_30_s.md) | “多少”题证据>30秒：证据区间内加密帧率(1/2 fps) | diagnostic |
| lvu-14 | 2026-10-17 | [14_2026-10-17_lvbench_how_many_with_evidence_span_10.md](reports/14_2026-10-17_lvbench_how_many_with_evidence_span_10.md) | “多少”题证据>10分钟：帧密度提升至约0.9 fps | diagnostic |
