# 线 2：文字记录在“记忆丢了”的题上补了什么（零 GPU，2026-11-03）

**被拦的步骤**：无。

**偏离说明**
1. “记录弄错的 lost 题”不存在：lost 的定义是细节库 A 三次都错，记录只能修好、不能弄错（同流 ovo-20 / ovo-21 / ovo-49 里只有 0–2 题“细节库 A 对、加记录错”）。“弄错”一组改为：细节库 A 多数答对且完整 KV 答对、本视频记录 5 次中最多 1 次对、别的视频记录 5 次中至少 4 次对的题（共 24 题，随机读 15 道）。
2. 线 1 的存储丢失分类还没出来。按任务说明改用代理：err_rows 的分法（没存下 nb=0 共 25 题 / 存下且放大 ×16 能修 27 题 / 存下且放大也修不了 83 题 / 1 题放大结果缺失），以及已有存储变体是否救回（放大、16K 预算、随机重抽存储、读前重置循环状态、别的视频存储、只用最近窗口）。根因矩阵的 boost 列与 err_rows 的放大列在 lost 上有 5 题不一致（矩阵记 31 题放大能修，err_rows 记 29 题，其中存下的有 27 题、没存下的 2 题按没存下计）；分组用的是 err_rows。
3. 选择偏差：细节库 A 第三次运行（A3）就是 ovo-18 的 main（1,549 题里 7 题不同，余量最大差 0.0），第二次运行（A2）就是 ovo-22 的 main（2 题不同）。所以 ovo-18 与 ovo-22 的 main 在 lost 上按构造是 0%。ovo-20、ovo-21、ovo-49 的细节库 A 读法与 A1–A3 是独立运行，在 lost 上分别只对 2、2、4 题（重跑翻对率 1.5–2.9%）。下文“同流修好”在 ovo-18 上偏乐观，所以每张表都同时给出 ovo-21 / ovo-49。
4. 匹配对照：从答对组（细节库 A 与完整 KV 都对）里按题型、证据长度分档、证据到提问的距离分档，每道 lost 题配 3 道、不放回；部分格子不够，最后是 389 题，不是 408 题。
5. ovo-47 的 a_rec 带时间标记（48 段），不是纯细节库 A + 记录，只作参照。ovo-22 没有 +2K 的完整记录读法，只有同预算读法。
6. 第三层（模块）：这些运行都没有保存注意力份额或隐状态。改用已有的模块拆分读法：ovo-21 的“读记录后还原循环状态”（只留记录的 KV）和“去掉记录 KV、只留它造成的循环状态”，以及它们在别的视频记录上的同款读法。
7. 词面规则（正确选项 ≥50% 实词出现在文本中，且命中率高于所有错误选项）是自动的，排除了 14 道选项全是数字的 lost 题。读原文共 51 题，由我一个人判断，没有人工复核，也没有看帧。
8. 判定规则在读原文之前写好，但写在第一张同流表出来之后。全部区间都是按视频重采样 2,000 次。没有改 ledger.csv、closed.md、superseded.md、RUNNING.md，没有用 GPU。

**先验检查**：文字记录相关的实验有 ovo-16、ovo-18、ovo-20/21/22、ovo-47/48/49 和多角度汇总 (v4ed6f853)，它们都按题型或钟点题拆分，没有在 lost / 宽口径题集上拆过记录的作用。根因报告（v8cd6a355）把“加一路文字记录”列为 lost 的可能对策，但没有测过。本报告所有数字都用已存的逐题结果重算，不重复做任何 GPU 实验。

**输入**：Spartan `ovo_bench/results/` 下 lvb_s18、r20、r21、r22、r47、r49、t48 的逐题 jsonl；`analysis_ideation12/err_rows.json`；lvb_abl；`data/lvb_full_stream.jsonl`（证据时段）；`lvb_s18/rec/<video>.json`（record 与合并前 events）；`memory_splice/results/lvb_cap_hr`（高清描述）；根因矩阵 v5d2f2838。

---
## 一句话结论
文字记录在 lost 136 题上同流修好 34–37 题、几乎不弄错，但其中大部分是“加一段 2K 文字”这个操作本身带来的：别的视频的记录也修好 23%（28/121），而细节库 A 自己重跑只翻对 1.5–2.9%。本视频内容特有的部分（本视频记录 − 别的视频记录）是 +6 到 +10 题，五次运行方向一致，但区间都包含 0，属于“区间太宽测不出”。原因在写入：在只给文字的读法里，记录对 lost 题携带的信息显著少于匹配对照（本视频 − 别的视频，lost 比对照少 14.6 分 [−27.1, −1.4]）。同一时段的高清描述对两组携带的信息差不多（−2.7 [−15.8, +9.3]）。也就是说，存储丢掉的细节，记录多半也没写下来；两者丢失的东西相关，不互补。

## 0. 判定规则（读原文之前写定）
- 修好 = 基线读法错、新读法对；弄错 = 反过来；净增益 = 修好 − 弄错。同流比较 = 同一个作业、同一条流里的两种读法；跨运行只作参照。
- 随机翻转基准：细节库 A 独立重跑（ovo-20/21/49 的 main 对 A1–A3），在 lost 上翻对 1.5–2.9%。
- 内容对照：同一条流里换成别的视频的记录（同长度；1,387 题有配对）。
- 三档：效应显著且对照通过 / 对照不过（效应显著，但别的视频记录也能做到）/ 区间太宽测不出。
- “稳定修好” = 5 次记录运行（ovo-18 rec、ovo-20 rec、ovo-21 rec、ovo-49 a_rec、ovo-47 a_rec）中至少 4 次对；“本视频特有修好” = 稳定修好，且 5 种别的视频记录读法全错。

## 1. 各题组的修好 / 弄错（同流，+2K 记录 对 只看画面）
| group | comparison | n | base_acc | new_acc | fixed | broken | net | ci |
|---|---|---|---|---|---|---|---|---|
| lost (136) | ovo-18 +2K record | 136 | 0.0 | 27.2 | 37 | 0 | 37 | [+20.0, +34.3] |
| lost (136) | ovo-18 other video +2K | 121 | 0.0 | 23.1 | 28 | 0 | 28 | [+16.9, +29.6] |
| lost (136) | ovo-21 +2K record | 136 | 1.5 | 27.9 | 37 | 1 | 36 | [+18.9, +34.0] |
| lost (136) | ovo-49 +2K record | 136 | 2.9 | 26.5 | 34 | 2 | 32 | [+15.9, +30.9] |
| wide: A majority wrong & full right | ovo-18 +2K record | 199 | 4.5 | 34.7 | 65 | 5 | 60 | [+22.9, +37.4] |
| wide: A majority wrong & full right | ovo-18 other video +2K | 176 | 5.1 | 29.5 | 46 | 3 | 43 | [+17.6, +31.3] |
| wide: A majority wrong & full right | ovo-21 +2K record | 199 | 5.5 | 34.2 | 63 | 6 | 57 | [+21.4, +35.5] |
| wide: A majority wrong & full right | ovo-49 +2K record | 199 | 10.1 | 32.7 | 51 | 6 | 45 | [+15.4, +29.5] |
| reverse: A majority right & full wrong | ovo-18 +2K record | 113 | 97.3 | 66.4 | 2 | 37 | -35 | [-39.8, -21.6] |
| reverse: A majority right & full wrong | ovo-18 other video +2K | 96 | 96.9 | 59.4 | 2 | 38 | -36 | [-48.3, -26.8] |
| reverse: A majority right & full wrong | ovo-21 +2K record | 113 | 92.0 | 65.5 | 4 | 34 | -30 | [-36.1, -17.1] |
| reverse: A majority right & full wrong | ovo-49 +2K record | 113 | 92.9 | 65.5 | 3 | 34 | -31 | [-37.4, -17.6] |
| D1 distraction (121) | ovo-18 +2K record | 121 | 0.0 | 8.3 | 10 | 0 | 10 | [+4.0, +13.3] |
| D1 distraction (121) | ovo-18 other video +2K | 106 | 0.0 | 5.7 | 6 | 0 | 6 | [+2.0, +10.0] |
| D1 distraction (121) | ovo-21 +2K record | 121 | 0.0 | 8.3 | 10 | 0 | 10 | [+4.0, +13.3] |
| D1 distraction (121) | ovo-49 +2K record | 121 | 1.7 | 8.3 | 9 | 1 | 8 | [+1.8, +11.6] |
| D2 (229) | ovo-18 +2K record | 229 | 0.0 | 8.7 | 20 | 0 | 20 | [+5.5, +12.2] |
| D2 (229) | ovo-18 other video +2K | 207 | 0.0 | 6.3 | 13 | 0 | 13 | [+3.1, +9.6] |
| D2 (229) | ovo-21 +2K record | 229 | 0.0 | 8.3 | 19 | 0 | 19 | [+4.9, +12.1] |
| D2 (229) | ovo-49 +2K record | 229 | 2.6 | 8.3 | 17 | 4 | 13 | [+1.7, +10.1] |
| all 1549 | ovo-18 +2K record | 1549 | 54.1 | 55.3 | 122 | 103 | 19 | [-0.5, +3.0] |
| all 1549 | ovo-18 other video +2K | 1387 | 54.6 | 53.1 | 84 | 105 | -21 | [-3.3, +0.2] |
| all 1549 | ovo-21 +2K record | 1549 | 54.0 | 55.0 | 123 | 107 | 16 | [-0.8, +2.9] |
| all 1549 | ovo-49 +2K record | 1549 | 54.9 | 54.9 | 107 | 106 | 1 | [-1.5, +1.7] |
| matched right control (A&full right) | ovo-18 +2K record | 389 | 98.5 | 88.9 | 2 | 39 | -37 | [-12.8, -6.4] |
| matched right control (A&full right) | ovo-18 other video +2K | 363 | 98.3 | 87.9 | 2 | 40 | -38 | [-13.9, -7.1] |
| matched right control (A&full right) | ovo-21 +2K record | 389 | 98.7 | 88.9 | 3 | 41 | -38 | [-13.2, -6.6] |
| matched right control (A&full right) | ovo-49 +2K record | 389 | 97.7 | 89.5 | 2 | 34 | -32 | [-11.5, -5.3] |

要点：
- lost 上的毛增益（+37 题）显著，但内容对照不过：别的视频记录在同样的题上也 +28（121 题）。宽口径 199 题情况相同（+60 对 +43）。
- 记录在“完整 KV 也错”的组（难题一、难题二）上只修好 8–9%，而在 lost 上修好 27%。这一点和别的视频记录一样（5.7–6.3% 对 23%），所以 lost 题本身更“脆”：完整 KV 能答对、细节库 A 的余量小，任何输入扰动都能翻过来。按余量分档，余量 > −0.5 时别的视频记录翻对 54%，余量 < −2 时为 0%。
- 全集净增益几乎都被答对组的弄错抵掉：答对组 835 题弄错 94–102 题，与别的视频记录弄错的数量（102）相同。这一项是加文字本身的代价，和内容无关。

## 2. 本视频内容特有的部分：本视频记录 − 别的视频记录（同流）
| group | comparison | n | base_acc | new_acc | fixed | broken | net | ci |
|---|---|---|---|---|---|---|---|---|
| lost (136) | ovo-18 +2K: record - other video | 121 | 23.1 | 28.9 | 23 | 16 | 7 | [-3.4, +15.3] |
| lost (136) | ovo-18 same budget: record - other video | 121 | 22.3 | 30.6 | 22 | 12 | 10 | [-0.9, +18.0] |
| lost (136) | ovo-21 +2K: record - other video | 121 | 23.1 | 29.8 | 24 | 16 | 8 | [-2.6, +16.1] |
| lost (136) | ovo-20 same budget: record - other video | 121 | 24.8 | 29.8 | 18 | 12 | 6 | [-3.4, +13.2] |
| lost (136) | ovo-22 same budget: record - other video | 121 | 24.0 | 29.8 | 20 | 13 | 7 | [-3.2, +14.7] |
| lost: not_stored | ovo-18 +2K: record - other video | 19 | 21.1 | 21.1 | 3 | 3 | 0 | [-23.5, +27.8] |
| lost: not_stored | ovo-18 same budget: record - other video | 19 | 15.8 | 36.8 | 5 | 1 | 4 | [+0.0, +50.0] |
| lost: not_stored | ovo-21 +2K: record - other video | 19 | 21.1 | 26.3 | 4 | 3 | 1 | [-20.8, +35.3] |
| lost: not_stored | ovo-20 same budget: record - other video | 19 | 26.3 | 31.6 | 3 | 2 | 1 | [-15.0, +31.2] |
| lost: not_stored | ovo-22 same budget: record - other video | 19 | 21.1 | 36.8 | 4 | 1 | 3 | [-4.5, +41.2] |
| lost: stored_boost_fixes | ovo-18 +2K: record - other video | 26 | 30.8 | 30.8 | 6 | 6 | 0 | [-23.1, +24.0] |
| lost: stored_boost_fixes | ovo-18 same budget: record - other video | 26 | 30.8 | 23.1 | 5 | 7 | -2 | [-29.6, +15.4] |
| lost: stored_boost_fixes | ovo-21 +2K: record - other video | 26 | 30.8 | 30.8 | 6 | 6 | 0 | [-23.1, +24.0] |
| lost: stored_boost_fixes | ovo-20 same budget: record - other video | 26 | 30.8 | 23.1 | 4 | 6 | -2 | [-30.8, +16.0] |
| lost: stored_boost_fixes | ovo-22 same budget: record - other video | 26 | 34.6 | 23.1 | 4 | 7 | -3 | [-34.6, +12.0] |
| lost: stored_boost_fails | ovo-18 +2K: record - other video | 75 | 21.3 | 30.7 | 14 | 7 | 7 | [-2.7, +21.3] |
| lost: stored_boost_fails | ovo-18 same budget: record - other video | 75 | 21.3 | 32.0 | 12 | 4 | 8 | [+0.0, +21.5] |
| lost: stored_boost_fails | ovo-21 +2K: record - other video | 75 | 21.3 | 30.7 | 14 | 7 | 7 | [-2.7, +21.3] |
| lost: stored_boost_fails | ovo-20 same budget: record - other video | 75 | 22.7 | 32.0 | 11 | 4 | 7 | [+0.0, +19.5] |
| lost: stored_boost_fails | ovo-22 same budget: record - other video | 75 | 21.3 | 30.7 | 12 | 5 | 7 | [-1.3, +20.3] |

全部题组（ovo-18 +2K）：
| group | comparison | n | base_acc | new_acc | fixed | broken | net | ci |
|---|---|---|---|---|---|---|---|---|
| lost (136) | ovo-18 +2K: record - other video | 121 | 23.1 | 28.9 | 23 | 16 | 7 | [-3.4, +15.3] |
| lost: not_stored | ovo-18 +2K: record - other video | 19 | 21.1 | 21.1 | 3 | 3 | 0 | [-23.5, +27.8] |
| lost: stored_boost_fixes | ovo-18 +2K: record - other video | 26 | 30.8 | 30.8 | 6 | 6 | 0 | [-23.1, +24.0] |
| lost: stored_boost_fails | ovo-18 +2K: record - other video | 75 | 21.3 | 30.7 | 14 | 7 | 7 | [-2.7, +21.3] |
| wide: A majority wrong & full right | ovo-18 +2K: record - other video | 176 | 29.5 | 36.4 | 35 | 23 | 12 | [-1.2, +15.7] |
| reverse: A majority right & full wrong | ovo-18 +2K: record - other video | 96 | 59.4 | 64.6 | 11 | 6 | 5 | [-2.3, +12.9] |
| matched right control (A&full right) | ovo-18 +2K: record - other video | 363 | 87.9 | 88.7 | 22 | 19 | 3 | [-2.8, +4.7] |
| grp=right | ovo-18 +2K: record - other video | 755 | 86.0 | 87.0 | 48 | 40 | 8 | [-1.8, +3.9] |
| grp=D1 | ovo-18 +2K: record - other video | 106 | 5.7 | 6.6 | 5 | 4 | 1 | [-4.0, +6.0] |
| grp=D2 | ovo-18 +2K: record - other video | 207 | 6.3 | 8.7 | 11 | 6 | 5 | [-1.5, +6.2] |
| grp=noclip | ovo-18 +2K: record - other video | 115 | 3.5 | 8.7 | 8 | 2 | 6 | [+0.8, +10.6] |
| grp=noise | ovo-18 +2K: record - other video | 83 | 43.4 | 50.6 | 17 | 11 | 6 | [-5.4, +20.0] |
| all 1549 | ovo-18 +2K: record - other video | 1387 | 53.1 | 55.4 | 112 | 79 | 33 | [+0.4, +4.5] |

- lost 上五次运行都是 +6 到 +10 题，区间下界在 −3.4 到 −0.9 之间，判为**区间太宽测不出**（方向一致，但五次运行用的是同一批记录文本，不能当作独立的五次重复）。
- 按子类看，内容特有的部分集中在“存下且放大也修不了”的 83 题（每次运行 +7 到 +8，同预算的两次下界正好是 0.0）。在“放大能修”的 27 题上是 0 到 −3；在“没存下”的 25 题上是 0 到 +4，题数太少，测不出。
- 全集上本视频内容特有的净增益是 +24 到 +33 题，其中 lost 占 6–10 题，“三次不一致”组占 6–9 题，“没有片段结果”组占 4–6 题，答对组 −1 到 +8 题。
- 逐题复现性很高：lost 里 37 题在 5 次记录运行里至少 4 次对，93 题 5 次全错，只有 6 题介于两者之间。37 道稳定修好题中，14 道别的视频记录也能稳定修好，21 道别的视频记录从未修好（其中 19 道有配对，即“本视频特有修好”）。

## 3. 与存储丢失类型是否互补
代理分类的交叉表（lost，Fisher 检验）：
| variant | record_kind | n | variant_rescues | both | record_only | variant_only | neither | odds_ratio | p |
|---|---|---|---|---|---|---|---|---|---|
| boost x16 | record fix >=3/5 | 135 | 31 | 11 | 26 | 20 | 78 | 1.65 | 0.26 |
| boost x16 | this-video specific fix | 135 | 31 | 6 | 13 | 25 | 91 | 1.68 | 0.379 |
| boost x16 | other-video fix >=3/5 | 135 | 31 | 12 | 17 | 19 | 87 | 3.23 | 0.012 |
| 16K budget | record fix >=3/5 | 136 | 24 | 6 | 31 | 18 | 81 | 0.87 | 1.0 |
| 16K budget | this-video specific fix | 136 | 24 | 3 | 16 | 21 | 96 | 0.86 | 1.0 |
| 16K budget | other-video fix >=3/5 | 136 | 24 | 5 | 24 | 19 | 88 | 0.96 | 1.0 |
| random redraw store | record fix >=3/5 | 136 | 30 | 9 | 28 | 21 | 78 | 1.19 | 0.817 |
| random redraw store | this-video specific fix | 136 | 30 | 4 | 15 | 26 | 91 | 0.93 | 1.0 |
| random redraw store | other-video fix >=3/5 | 136 | 30 | 9 | 20 | 21 | 86 | 1.84 | 0.211 |
| state reset | record fix >=3/5 | 136 | 31 | 12 | 25 | 19 | 80 | 2.02 | 0.113 |
| state reset | this-video specific fix | 136 | 31 | 6 | 13 | 25 | 92 | 1.7 | 0.377 |
| state reset | other-video fix >=3/5 | 136 | 31 | 8 | 21 | 23 | 84 | 1.39 | 0.467 |
| other video store | record fix >=3/5 | 136 | 20 | 8 | 29 | 12 | 87 | 2.0 | 0.18 |
| other video store | this-video specific fix | 136 | 20 | 3 | 16 | 17 | 100 | 1.1 | 1.0 |
| other video store | other-video fix >=3/5 | 136 | 20 | 8 | 21 | 12 | 95 | 3.02 | 0.038 |
| recent window only | record fix >=3/5 | 136 | 30 | 10 | 27 | 20 | 79 | 1.46 | 0.486 |
| recent window only | this-video specific fix | 136 | 30 | 4 | 15 | 26 | 91 | 0.93 | 1.0 |
| recent window only | other-video fix >=3/5 | 136 | 30 | 11 | 18 | 19 | 88 | 2.83 | 0.041 |
| evidence clip only | record fix >=3/5 | 91 | 59 | 17 | 4 | 42 | 28 | 2.83 | 0.117 |
| evidence clip only | this-video specific fix | 91 | 59 | 11 | 1 | 48 | 31 | 7.1 | 0.05 |
| evidence clip only | other-video fix >=3/5 | 91 | 59 | 14 | 6 | 45 | 26 | 1.35 | 0.792 |

- 本视频特有的记录修好与各存储变体能否救回**互不相关**（优势比 0.8–1.7，p ≥ 0.37）：既不互补（不是专补存储救不回的题），也不重叠。
- 别的视频记录的修好，与放大、别的视频存储、只用最近窗口都正相关（优势比 2.8–3.2，p 0.012–0.041）：同一批脆弱题，任何扰动都能翻对。
- 本视频特有修好与“只给证据片段就对”强相关（优势比 7.1，p = 0.05；19 题中 12 题有片段结果：片段对 11 题、错 1 题）。
- 并集：任一存储变体（放大、16K、随机重抽、重置状态）救回 77 题，记录（≥3/5）修好 37 题，并集 89 题；只有记录能修好、存储变体都救不回的有 12 题。

## 4. 读原文（51 题，单人判断；逐题见 {{artifact:60dd9d31-9e97-428d-b743-5d478e18726b}}，原文摘录见 {{artifact:755b6c61-3400-4ba5-b65f-334ed5f1168a}}）
| 题组 | 读的题数 | 答案写在记录里 | 部分或隐含写了 | 记录里没写 |
|---|---|---|---|---|
| lost，本视频特有修好 | 19 | 7（729、1188、1344、2677、2786、4478、5080） | 1（357） | 11 |
| lost，别的视频也能修好 | 6 | 1（2837） | 1（978） | 4 |
| lost，没修好（词面规则提示可能写了） | 11 | 1（2376，写在一条 6,021 秒的合并行里，没有时刻） | 1（1699，只写了人名 Emma Stone，没写奖项） | 9 |

- 答案和时刻写在一起的修好题：1188（“At 87:25 … Fukuoka street”）、4478（行内子段“70:12–70:58 … green lights”）、357（行内“25:23”）、2677（行首 22:19 紧挨证据 21:50–22:30），以及别的视频也能修好的 2837（行内 33:33 书店、36:32 COIN-LOCKER）。其余写了答案的修好题没有对应时刻，靠的是顺序或概括词（729“Later, they clean”、1344“film wildlife”、2786 韩文店名“해장국”、5080“3 MEN TESTED”）。
- 本视频特有修好里有 11/19 题记录根本没写答案（例如 534 场景从院子到卧室、1234 讲台上有几个话筒、3997 球速 183 km/h、3356 番茄片上放的是黄瓜。3356 的记录里反而写了错误选项里的“onion”）。这些题细节库 A 的余量多在 −0.25 到 −1.0 之间（另有 2118 为 −3.21、3997 为 −2.33）。它们稳定翻对，说明本视频记录有某种非字面的作用（主题、人物、场景的匹配），但不是“记录写下了答案”。
- 词面规则（覆盖证据时刻的记录行偏向正确选项）把 lost 里的修好题和没修好题分得很清楚：稳定修好（≥3/5）35 道非数字题中 8 道，没修好的 87 道中只有 1 道（Fisher p = 0.0002）。所以记录一旦写了答案，几乎都能修好；“写了答案却没修好”很少见（读的 11 道中只有 2 道，且都写得很弱）。
- 覆盖证据时刻的记录行：lost 题中位时间跨度 1,272 秒，每题中位 1 行。行跨度超过 1,300 秒的 71 题里，本视频特有修好率只有 7%；900–1,300 秒的 38 题里是 24%。
- 合并前的事件也少写了 lost 的答案：事件偏向正确选项的比例，lost 9.0%（11/122），匹配对照 18.1%（64/354），Fisher p = 0.020。覆盖行偏向正确的比例 7.4% 对 11.9%（p = 0.23）。高清描述里通常写了答案（例如 2118“students reading books”、3356“tomato and cucumber”、600“red rose”），而合并前事件没写。

**记录弄错的对照题（15 道，细节库 A 与完整 KV 都对，本视频记录弄错、别的视频记录不弄错）**：8 道是本视频记录里有误导内容（3416 写成“braided hair”，答案是 dreadlocks；288 写“A mantis catches …”，选了 Mantis；4125 把 #365 列在 Komova（俄罗斯）旁边；2788 首餐写了“해장국, stew”，问的却是 Hannam 的那一餐；2096 写“(1945–2022)”，年份与错误选项共享；1120、302、1676 写了别的场景的相近内容）。5 道记录里没有任何相关内容（2284、1429、2871、671、746）。2 道判断不了。别的视频记录在这 15 道上都不弄错，说明本视频记录里的相关但不准确的内容会和画面条目竞争。这是写得不准的代价，不是长度的代价。

## 5. 已有变体在 lost 上的表现、上限
| group | comparison | n | base_acc | new_acc | fixed | broken | net | ci |
|---|---|---|---|---|---|---|---|---|
| lost (136) | ovo-18 +2K record | 136 | 0.0 | 27.2 | 37 | 0 | 37 | [+20.0, +34.3] |
| lost (136) | ovo-18 record same budget | 136 | 0.0 | 27.9 | 38 | 0 | 38 | [+20.8, +35.0] |
| lost (136) | ovo-18 hi-res record same budget | 136 | 0.0 | 31.6 | 43 | 0 | 43 | [+24.5, +39.3] |
| lost (136) | ovo-21 record line-head time removed | 136 | 1.5 | 27.9 | 37 | 1 | 36 | [+18.8, +33.8] |
| lost (136) | ovo-21 record shuffled order | 136 | 1.5 | 24.3 | 31 | 0 | 31 | [+15.9, +29.8] |
| lost (136) | ovo-22 first 8 words no time same budget | 136 | 0.0 | 26.5 | 36 | 0 | 36 | [+19.7, +33.6] |
| lost (136) | ovo-22 other video 8 words same budget | 121 | 0.0 | 26.4 | 32 | 0 | 32 | [+19.8, +33.6] |
| lost (136) | ovo-49 full record | 136 | 2.9 | 26.5 | 34 | 2 | 32 | [+15.9, +30.9] |
| lost (136) | ovo-49 all times removed | 136 | 2.9 | 25.0 | 33 | 3 | 30 | [+14.6, +29.6] |
| lost (136) | ovo-49 full minus all-times-removed | 136 | 25.0 | 26.5 | 8 | 6 | 2 | [-3.3, +6.2] |
| lost (136) | text only: record vs question only | 136 | 25.0 | 33.8 | 27 | 15 | 12 | [+0.0, +18.0] |
| lost (136) | text only: record vs other video | 121 | 32.2 | 35.5 | 23 | 19 | 4 | [-6.6, +13.7] |
| lost (136) | text only: delete evidence line | 136 | 33.8 | 25.0 | 5 | 17 | -12 | [-16.0, -2.1] |
| lost (136) | text only: evidence line -> pre-merge events (ideal) | 136 | 33.8 | 40.4 | 19 | 10 | 9 | [-0.9, +14.0] |
| lost (136) | text only: ideal - length control | 136 | 32.4 | 40.4 | 21 | 10 | 11 | [+0.0, +15.9] |
| lost (136) | text only: +-30s pre-merge events | 136 | 33.8 | 41.9 | 18 | 7 | 11 | [+1.5, +14.1] |
| lost (136) | evidence hi-res captions text vs question only | 135 | 24.4 | 52.6 | 51 | 13 | 38 | [+17.8, +38.6] |
| lost (136) | evidence clip only vs question only | 91 | 26.4 | 64.8 | 42 | 7 | 35 | [+24.2, +51.1] |

- 去掉全部时刻对 lost 无影响：ovo-49 完整记录 − 去掉全部时刻 +2 题 [−3.3, +6.2]（钟点题上的时刻作用不在 lost 上）。同预算、+2K、语义合并、高清记录、只留前 8 词，修好数都在 31–43 之间。别的视频的前 8 词也修好 32 题，所以这些差别都在扰动范围内。
- 只给文字时各层的正确率（lost 对 匹配对照）：只给问题 25.0 对 40.1；别的视频记录 32.2 对 35.5；本视频记录 33.8 对 54.5；同长度对照 32.4 对 56.6；覆盖行换成合并前事件（理想）40.4 对 64.8；只换 ±30 秒内事件 41.9 对 61.4；证据时段高清描述 52.6 对 70.7；只给证据片段（画面）64.8 对 85.2。
- 差中差（lost − 匹配对照，{{artifact:d94fa41a-2123-4849-a040-208257d1f5c2}}）：只给文字时本视频记录 − 别的视频记录 **−14.6 [−27.1, −1.4]**（显著）；高清描述 − 只给问题 −2.7 [−15.8, +9.3]；理想事件 − 只给问题 −9.2 [−21.1, +2.2]。所以 lost 题的证据在高清描述里写得和对照题一样好，到合并前事件已经少了一截，到合并后的记录就几乎不剩。
- 上限估计（暂定，基于只给文字的读法）：如果记录写得和证据时段高清描述一样好，lost 上内容可带来的净增益约为高清描述 − 只给问题 = +38 题（+28.2 分 [+17.8, +38.6]）。当前记录在只给文字时本视频 − 别的视频只有 +4 题。高清描述能答对、而别的视频记录在画面条件下答错的 lost 题有 49 道（121 道有配对），这是“写得完美”时 lost 上可再争取的题数上沿，约合全集 3.2 分。带画面时能兑现多少没有测过；对照组的比例（文字上 +65 题，画面上本视频 − 别的视频只 +3 题）说明兑现率可能很低。合并前事件按 ±30 秒取回，在 lost 上只给文字时比完整记录多 11 题 [+1.5, +14.1]（显著）；但理想事件 − 同长度对照为 +11 [+0.0, +15.9]，下界正好是 0。

## 6. 第三层：作用走哪条路（ovo-21 模块拆分，{{artifact:adddccc2-6a17-46ce-a4d5-5ad20332cf1b}}）
| group | comparison | n | base_acc | new_acc | fixed | broken | net | ci |
|---|---|---|---|---|---|---|---|---|
| lost (136) | ovo-21 full record (KV + state change) | 136 | 1.5 | 27.9 | 37 | 1 | 36 | [+18.9, +34.0] |
| lost (136) | ovo-21 record KV only (state restored) | 136 | 1.5 | 24.3 | 32 | 1 | 31 | [+15.9, +29.7] |
| lost (136) | ovo-21 record state only (KV dropped) | 136 | 1.5 | 19.9 | 25 | 0 | 25 | [+12.0, +25.2] |
| lost (136) | ovo-21 other video full | 121 | 1.7 | 23.1 | 27 | 1 | 26 | [+15.3, +28.1] |
| lost (136) | ovo-21 other video KV only | 121 | 1.7 | 19.0 | 22 | 1 | 21 | [+11.4, +23.7] |
| lost (136) | ovo-21 other video state only | 121 | 1.7 | 20.7 | 23 | 0 | 23 | [+12.2, +25.4] |
| lost (136) | ovo-21 this-other: full | 121 | 23.1 | 29.8 | 24 | 16 | 8 | [-2.6, +16.1] |
| lost (136) | ovo-21 this-other: KV only | 121 | 19.0 | 26.4 | 19 | 10 | 9 | [-0.9, +15.3] |
| lost (136) | ovo-21 this-other: state only | 121 | 20.7 | 22.3 | 11 | 9 | 2 | [-5.4, +8.3] |
| matched right control (A&full right) | ovo-21 full record (KV + state change) | 389 | 98.7 | 88.9 | 3 | 41 | -38 | [-13.2, -6.6] |
| matched right control (A&full right) | ovo-21 record KV only (state restored) | 389 | 98.7 | 90.2 | 4 | 37 | -33 | [-11.6, -5.6] |
| matched right control (A&full right) | ovo-21 record state only (KV dropped) | 389 | 98.7 | 91.0 | 2 | 32 | -30 | [-10.7, -5.0] |
| matched right control (A&full right) | ovo-21 other video full | 363 | 98.9 | 89.0 | 2 | 38 | -36 | [-13.8, -6.4] |
| matched right control (A&full right) | ovo-21 other video KV only | 363 | 98.9 | 92.3 | 3 | 27 | -24 | [-9.8, -3.7] |
| matched right control (A&full right) | ovo-21 other video state only | 363 | 98.9 | 90.4 | 1 | 32 | -31 | [-11.5, -5.9] |
| matched right control (A&full right) | ovo-21 this-other: full | 363 | 89.0 | 89.0 | 21 | 21 | 0 | [-3.9, +4.4] |
| matched right control (A&full right) | ovo-21 this-other: KV only | 363 | 92.3 | 90.4 | 16 | 23 | -7 | [-5.4, +1.4] |
| matched right control (A&full right) | ovo-21 this-other: state only | 363 | 90.4 | 91.2 | 10 | 7 | 3 | [-1.5, +3.3] |

- lost 上的毛修好两条路都能做到：只留记录 KV 修好 32 题，只留循环状态修好 25 题。别的视频记录的同款读法分别修好 22 和 23 题，所以循环状态这一路修好的题与内容无关（本视频 − 别的视频，只留状态 +2 [−5.4, +8.3]）。
- 内容特有的部分走记录 KV：只留 KV 时本视频 − 别的视频 +9 [−0.9, +15.3]，与完整读法的 +8 相当，判为区间太宽测不出，倾向于全部由 KV 承载。
- 含义：加文字时，循环状态被推动，这部分对脆弱题的翻转（以及对答对题的弄错）与内容无关；内容的作用要靠答题时注意到记录 token。更深一层（哪一层注意到记录里写答案的那一行）现有数据测不了，需要 GPU 读注意力。

## 7. 对写入方法的含义
1. 记录在 lost 上的作用受限于“写没写下”：没写答案的题几乎修不好，写了就几乎都能修好（Fisher p = 0.0002）。lost 题的答案多是细节（颜色、数量、屏幕上的数字、谁对谁做了什么），合并前事件就已经比对照题少写一半（9.0% 对 18.1%），合并后几乎不剩。要接近完整 KV，记录的改进方向是**写入时记下细节**（问题无关的细粒度事实：屏幕文字、数字、颜色、动作的施受），而不是时间格式（去掉全部时刻在 lost 上 +2 [−3.3, +6.2]）或合并顺序。
2. 合并粒度有关但不是主因：覆盖行跨度超过 1,300 秒时特有修好率 7%，900–1,300 秒时 24%；只给文字时按 ±30 秒取回合并前事件 +11 题（显著）。这些都受第 1 条限制：事件里本来就没写的，取回也补不上。
3. 写得不准会伤及答对题：本视频记录里相关但错误的词（braided、mantis、列表里相邻的人名）会把画面已答对的题拉错；这部分代价和长度无关（别的视频记录不弄错这些题）。所以加细节时措辞要准，宁可少写，不要写近似词。
4. 与存储不互补：记录特有的修好与存储变体能否救回无关，也不集中在“没存下”的题上。不能指望记录专门补存储的丢失。存储丢掉的细节，记录写入时多半也没看清或没写下（同一批题，同一类细节）。
5. 评估提示：lost 题集上任何扰动都能翻对约 20–30%（别的视频记录 23%、别的视频存储 15%、重抽存储 22%）。以后在 lost 或宽口径子集上测新方法，必须带别的视频（或同长度无关内容）对照，否则会把扰动当成方法收益。

## 文件
- 各题组修好/弄错：{{artifact:cccd6122-5e90-412d-b098-0273399d7cf8}}
- 本视频 − 别的视频：{{artifact:7a56d75d-7cc3-41d4-bdfa-7bf9460cef17}}
- 变体与上限：{{artifact:0b2d5739-2596-49ea-8fb5-d691530acb3f}}
- 模块拆分：{{artifact:adddccc2-6a17-46ce-a4d5-5ad20332cf1b}}
- 差中差：{{artifact:d94fa41a-2123-4849-a040-208257d1f5c2}}
- 互补性交叉表：{{artifact:3e26046b-913a-45a2-bb7d-56c70f1d1d0d}}
- lost 逐题表（含各读法、子类、词面标记）：{{artifact:b319598a-4f4b-4369-a761-c2c4c27973a0}}
- 读原文 51 题判断：{{artifact:60dd9d31-9e97-428d-b743-5d478e18726b}}；原文摘录：{{artifact:755b6c61-3400-4ba5-b65f-334ed5f1168a}}
