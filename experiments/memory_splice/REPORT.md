# memory_splice 报告目录

本目录的实验报告已按 research-records 规范拆成每个实验一个文件，放在 `reports/`，写完即冻结，更正只能在文件末尾追加。
原来的整份报告备份在 `reports/_legacy_REPORT_2026-10-25.md`（只作存档，不要再往里写）。新实验写成新的 `reports/NN_日期_<slug>.md`，并在 `../ledger.csv` 追加一行。

| 台账 id | 日期 | 报告 | 内容 | 判定 |
|---|---|---|---|---|
| ms-01 | 2026-10-19 | [01_2026-10-19_option_b_lora_on_qwen3_5_9b.md](reports/01_2026-10-19_option_b_lora_on_qwen3_5_9b.md) | 在门控DeltaNet层上做LoRA，用延迟回忆训练循环状态 | positive |
| ms-02 | 2026-10-20 | [02_2026-10-20_option_c_step_1_training_free_check.md](reports/02_2026-10-20_option_c_step_1_training_free_check.md) | 免训练检验记忆写入规则：与记忆条目比较还是与上一段比较 | diagnostic |
| ms-03 | 2026-10-20 | [03_2026-10-20_option_c_step_1b_token_level_rule.md](reports/03_2026-10-20_option_c_step_1b_token_level_rule.md) | 免训练对比：按token解释比例合并 vs 均值余弦合并 | diagnostic |
| ms-04 | 2026-10-20 | [04_2026-10-20_option_c_step_2_minimal_trainable_memory.md](reports/04_2026-10-20_option_c_step_2_minimal_trainable_memory.md) | 方案C：最小可训练记忆分支（冻结主干，16个记忆token） | superseded |
| ms-05 | 2026-10-20 | [05_2026-10-20_option_c_routing_checks_before_full_training.md](reports/05_2026-10-20_option_c_routing_checks_before_full_training.md) | 方案C全量训练前的路由检查：打断证据拼接、梯度、误差路由 | diagnostic |
| ms-06 | 2026-10-20 | [06_2026-10-20_detail_retention_check_which_evicted_evidence_tokens.md](reports/06_2026-10-20_detail_retention_check_which_evicted_evidence_tokens.md) | 保留被移出证据块中一部分原始KV，比较选token规则 | kept |
| ms-07 | 2026-10-20 | [07_2026-10-20_window_level_summary_check_kv_of_a.md](reports/07_2026-10-20_window_level_summary_check_kv_of_a.md) | 每块后插入文本摘要提示，免训练检验摘要token的KV | negative |
| ms-08 | 2026-10-20 | [08_2026-10-20_two_stage_read_check_training_free.md](reports/08_2026-10-20_two_stage_read_check_training_free.md) | 免训练两阶段读取：每块保留5%原始KV加地标键 | kept |
| ms-09 | 2026-10-20 | [09_2026-10-20_lvbench_training_free_raw_token_store_at.md](reports/09_2026-10-20_lvbench_training_free_raw_token_store_at.md) | LVBench小时级免训练原始token存储(按后续使用保留) | kept |
| ms-10 | 2026-10-20 | [10_2026-10-20_residual_selection_within_evidence.md](reports/10_2026-10-20_residual_selection_within_evidence.md) | 按低秩摘要的残差(预测编码)选择证据token | negative |
| ms-11 | 2026-10-20 | [11_2026-10-20_breakfast_segmenting_by_the_model_s_summary.md](reports/11_2026-10-20_breakfast_segmenting_by_the_model_s_summary.md) | 用模型摘要token状态与视觉均值状态做动作分段 | diagnostic |
| ms-12 | 2026-10-20 | [12_2026-10-20_segment_label_module_small_scale_training.md](reports/12_2026-10-20_segment_label_module_small_scale_training.md) | 小规模训练片段标签模块，检验分段与问题找证据 | negative |
| ms-13 | 2026-10-21 | [13_2026-10-21_overnight_run_2026_10_21_fixed_budget.md](reports/13_2026-10-21_overnight_run_2026_10_21_fixed_budget.md) | LVBench固定4096额外存储：片段组织、训练标签与细节打分器 | negative |
| ms-14 | 2026-10-21 | [14_2026-10-21_stage_5_coarse_tokens_per_group_as.md](reports/14_2026-10-21_stage_5_coarse_tokens_per_group_as.md) | 每组合并成粗token作为额外KV(训练复现注意力输出/重建) | negative |
| ms-15 | 2026-10-21 | [15_2026-10-21_route_2_pilot_training_the_model_to.md](reports/15_2026-10-21_route_2_pilot_training_the_model_to.md) | 训练读取器(独立门控分支或LoRA)读合并token | negative |
| ms-16 | 2026-10-21 | [16_2026-10-21_beacon_memory_step_1.md](reports/16_2026-10-21_beacon_memory_step_1.md) | 信标记忆第1步：每块后8个可学信标token读上下文 | negative |
| ms-17 | 2026-10-21 | [17_2026-10-21_beacon_overfit_check.md](reports/17_2026-10-21_beacon_overfit_check.md) | 信标过拟合检查：32个训练样本上加入互换对比约束 | diagnostic |
| ms-18 | 2026-10-22 | [18_2026-10-22_beacon_memory_with_swap_contrast_training_at.md](reports/18_2026-10-22_beacon_memory_with_swap_contrast_training_at.md) | 信标记忆加互换对比约束，1200样本规模训练 | negative |
| ms-19 | 2026-10-22 | [19_2026-10-22_trained_state_option_c_memory_raw_details.md](reports/19_2026-10-22_trained_state_option_c_memory_raw_details.md) | 训练过的循环状态及方案C记忆在已有原始细节时的增益 | negative |
| ms-20 | 2026-10-22 | [20_2026-10-22_memc4_smoke.md](reports/20_2026-10-22_memc4_smoke.md) | 有界片段记忆单元第4版冒烟测试与累加器修正 | infra |
| ms-21 | 2026-10-22 | [21_2026-10-22_memc4_bounded_segment_units_raw_details_trained.md](reports/21_2026-10-22_memc4_bounded_segment_units_raw_details_trained.md) | 有界片段单元加原始细节，带原始细节与他视频对比训练 | negative |
| ms-22 | 2026-10-22 | [22_2026-10-22_evidence_gap_diagnosis_and_detail_dropout_training.md](reports/22_2026-10-22_evidence_gap_diagnosis_and_detail_dropout_training.md) | 证据缺口诊断与证据细节随机丢弃训练(首版) | superseded |
| ms-23 | 2026-10-22 | [23_2026-10-22_detail_dropout_with_all_evidence_visits.md](reports/23_2026-10-22_detail_dropout_with_all_evidence_visits.md) | 丢弃所有证据访问的原始细节训练通用记忆(修正版) | positive |
| ms-24 | 2026-10-22 | [24_2026-10-22_routing_accuracy_vs_true_source_video.md](reports/24_2026-10-22_routing_accuracy_vs_true_source_video.md) | 记忆路由与真实来源视频的一致性诊断 | diagnostic |
| ms-25 | 2026-10-22 | [25_2026-10-22_video_model_as_offline_segmentation_teacher_breakfast.md](reports/25_2026-10-22_video_model_as_offline_segmentation_teacher_breakfast.md) | 视频大模型整段观看后输出带时间戳的动作分段作教师 | negative |
| ms-26 | 2026-10-22 | [26_2026-10-22_video_model_per_clip_action_labels_breakfast.md](reports/26_2026-10-22_video_model_per_clip_action_labels_breakfast.md) | 视频大模型逐片段回答动作并按答案文本分组 | negative |
| ms-27 | 2026-10-22 | [27_2026-10-22_upper_bound_route_by_true_merge_cost.md](reports/27_2026-10-22_upper_bound_route_by_true_merge_cost.md) | 上界：按真实合并代价(注意力输出误差)路由 | diagnostic |
| ms-28 | 2026-10-22 | [28_2026-10-22_which_details_to_drop_per_chunk_vs.md](reports/28_2026-10-22_which_details_to_drop_per_chunk_vs.md) | 细节丢弃分配：按块平均还是按片段按需 | negative |
| ms-29 | 2026-10-23 | [29_2026-10-23_larger_general_units_at_a_fixed_total.md](reports/29_2026-10-23_larger_general_units_at_a_fixed_total.md) | 固定总预算576 token下增大通用记忆单元(64/128 token) | superseded |
| ms-30 | 2026-10-23 | [30_2026-10-23_reconstruction_objective_on_the_option_c_compressor.md](reports/30_2026-10-23_reconstruction_objective_on_the_option_c_compressor.md) | 在方案C压缩器上加入注意力输出重建目标 | negative |
| ms-31 | 2026-10-23 | [31_2026-10-23_lvbench_general_memory_at_a_fixed_total.md](reports/31_2026-10-23_lvbench_general_memory_at_a_fixed_total.md) | LVBench固定总预算4096下加入NExT-QA训练的通用记忆 | negative |
| ms-32 | 2026-10-23 | [32_2026-10-23_code_audit_and_general_detail_fusion_tests.md](reports/32_2026-10-23_code_audit_and_general_detail_fusion_tests.md) | 代码审计，并测试通用记忆与细节互补融合及键增益 | diagnostic |
| ms-33 | 2026-10-23 | [33_2026-10-23_joint_reconstruction_unit_surviving_details.md](reports/33_2026-10-23_joint_reconstruction_unit_surviving_details.md) | 联合重建：记忆单元加存活细节共同复现完整块注意力 | negative |
| ms-34 | 2026-10-24 | [34_2026-10-24_64_token_retrain_tight_budgets_trained_reader.md](reports/34_2026-10-24_64_token_retrain_tight_budgets_trained_reader.md) | 64-token单元多样化重训、低总预算测试与训练读出LoRA | negative |
| ms-35 | 2026-10-24 | [35_2026-10-24_semantic_merging_of_fixed_16_s_chunks.md](reports/35_2026-10-24_semantic_merging_of_fixed_16_s_chunks.md) | 固定16秒块的语义合并：规则搜索、oracle分组与边界检测 | positive |
| ms-36 | 2026-10-24 | [36_2026-10-24_what_counts_as_the_same_unit_breakfast.md](reports/36_2026-10-24_what_counts_as_the_same_unit_breakfast.md) | 什么算同一单元：Breakfast动作边界检查与任务定义的合并代价 | diagnostic |
| ms-37 | 2026-10-24 | [37_2026-10-24_in_distribution_detail_store_real_tokens_with.md](reports/37_2026-10-24_in_distribution_detail_store_real_tokens_with.md) | 分布内细节存储：用真实被移出token加计数代表相似组 | kept |
| ms-38 | 2026-10-24 | [38_2026-10-24_lvbench_failure_analysis_where_does_full_kv.md](reports/38_2026-10-24_lvbench_failure_analysis_where_does_full_kv.md) | LVBench全KV失败分析：分心、整合还是感知 | diagnostic |
| ms-39 | 2026-10-24 | [39_2026-10-24_audit_of_the_lvbench_question_aware_upper.md](reports/39_2026-10-24_audit_of_the_lvbench_question_aware_upper.md) | 代码审计LVBench问题感知上界的计算方式 | infra |
| ms-40 | 2026-10-24 | [40_2026-10-24_long_training_streams.md](reports/40_2026-10-24_long_training_streams.md) | 构建1500条长训练流(NExT-QA训练视频，问题距证据约31分钟) | infra |
| ms-41 | 2026-10-24 | [41_2026-10-24_re_feeding_evidence_recurrent_state_vs_positions.md](reports/41_2026-10-24_re_feeding_evidence_recurrent_state_vs_positions.md) | 重新喂入证据：循环状态与位置的作用(离线机制检查) | diagnostic |
| ms-42 | 2026-10-24 | [42_2026-10-24_re_feeding_factorial_answer_time_state_x.md](reports/42_2026-10-24_re_feeding_factorial_answer_time_state_x.md) | 重新喂入的析因实验：作答时状态×窗口×证据编码 | killed |
| ms-43 | 2026-10-24 | [43_2026-10-24_localisation_step_0_untrained_localisers_on_the.md](reports/43_2026-10-24_localisation_step_0_untrained_localisers_on_the.md) | 定位第0步：未训练定位器(隐状态索引、是/否探针)找证据块 | diagnostic |
| ms-44 | 2026-10-24 | [44_2026-10-24_text_memory_pilot.md](reports/44_2026-10-24_text_memory_pilot.md) | 文本记忆试点：视频转文字笔记，模型增删合并，在线训练保留 | killed |
| ms-45 | 2026-10-24 | [45_2026-10-24_localisation_step_1_trained_streaming_index_2.md](reports/45_2026-10-24_localisation_step_1_trained_streaming_index_2.md) | 定位第1步：按视频两折训练双塔流式索引 | killed |
| ms-46 | 2026-10-25 | [46_2026-10-25_evo_2_singular_value_renormalisation_of_the.md](reports/46_2026-10-25_evo_2_singular_value_renormalisation_of_the.md) | 对携带的DeltaNet状态做奇异值重归一化后再作答 | killed |
| ms-47 | 2026-10-25 | [47_2026-10-25_evo_1_answer_time_fresh_rebuild_from.md](reports/47_2026-10-25_evo_1_answer_time_fresh_rebuild_from.md) | 存输入嵌入代替KV，作答时用新状态重新编码 | killed |
| ms-48 | 2026-10-25 | [48_2026-10-25_interpreter_2_b_second_order_merged_keys.md](reports/48_2026-10-25_interpreter_2_b_second_order_merged_keys.md) | 二阶合并键(均值加主方向展开)代表相似token组 | killed |
| ms-49 | 2026-10-25 | [49_2026-10-25_evo_3_reflection_counter_heads.md](reports/49_2026-10-25_evo_3_reflection_counter_heads.md) | 反射式计数头(步长范围0-2 vs 0-1)用于动作计数 | killed |
| ms-50 | 2026-10-25 | [50_2026-10-25_question_answer_ttt_on_self_generated_text.md](reports/50_2026-10-25_question_answer_ttt_on_self_generated_text.md) | 在自生成字幕与自问自答上做测试时LoRA训练 | killed |
| ms-51 | 2026-10-25 | [51_2026-10-25_representation_analyses.md](reports/51_2026-10-25_representation_analyses.md) | 表征分析：TTT损伤、合并记忆无内容原因、分组存储内容 | diagnostic |
| ms-52 | 2026-10-25 | [52_2026-10-25_unified_kv_design.md](reports/52_2026-10-25_unified_kv_design.md) | 统一KV设计：窗口+携带状态+有界真实KV存储(设计与预注册) | infra |
| ms-53 | 2026-10-25 | [53_2026-10-25_question_answer_ttt_write_repair.md](reports/53_2026-10-25_question_answer_ttt_write_repair.md) | 修复测试时LoRA写入的四种变体(MLP-only、答案文本目标、离线) | killed |
| ms-54 | 2026-10-25 | [54_2026-10-25_unified_kv_design_results.md](reports/54_2026-10-25_unified_kv_design_results.md) | 统一KV设计结果：分组真实代表+计数存储与读出LoRA | kept |
| ms-55 | 2026-10-25 | [55_2026-10-25_self_captions_into_native_deltanet_state.md](reports/55_2026-10-25_self_captions_into_native_deltanet_state.md) | 自写描述插进流里写进原生 DeltaNet 快权重 | killed |
| ms-56 | 2026-10-26 | [56_2026-10-26_separate_text_stream_for_self_captions.md](reports/56_2026-10-26_separate_text_stream_for_self_captions.md) | 自写描述放在独立文字流，回答时并入视觉流 | kept |
| ms-57 | 2026-10-26 | [57_2026-10-26_caption_check_on_evidence_spans.md](reports/57_2026-10-26_caption_check_on_evidence_spans.md) | 证据时段描述核对与描述 KV 读取的表征检查 | diagnostic |
