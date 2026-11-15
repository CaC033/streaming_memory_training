# ovo-124 现有投影层能否分开“相近但不对”的描述（不训练）

日期 2026-11-15；作业 2 个（m124 35113778 用 Qwen 打分，702 秒；m124w 35113780 WeMM 文字编码，236 秒；都 COMPLETED，NVIDIA L40S），合计 0.26 GPU 小时（sacct，938 秒；上限 0.5 小时）；不训练，单次运行。题目由 m124prep.py 在登录节点上用 CPU 生成。

## 0 与任务书不同的地方

1. “本片段的那一句”的取法：把片段描述里的完整句子（8–40 个 token，且是某个重叠场景的原句）按“所在场景与这 30 秒重叠的多少”排序，取第一句。600 题里 559 题来自重叠最多的场景；其余 41 题重叠最多的场景在描述里没有合格句子，用了下一个场景。场景的起止时间取自 data/vript/cutmeta（与 vript_build.py 相同）。
2. 不对的句子用同样的规则从它所在片段的句子里取：先取长度在 ±30% 内的第一句，没有就取长度最接近的。N1、N2 全部 600 题在 ±30% 内；N3 的片段是固定的（余弦最高的那个），563 题在 ±30% 内。
3. 转置比较多做了一组：本片段的那一句用 N1（别的源视频）片段的记录来读，作为第一阶段检查的直接对应。
4. “没有片段记录时的分数相同”这一条核对的做法：每道题在读完别的片段之后把本句“不给片段记录”的分数重算一次，与先前的值比较。
5. 题目（items.json）是在写定读法之前生成的；生成时只用到文字和 WeMM 向量，没有任何模型打分。

## 1 结论

600 个 Vript 验证片段（30 个源视频）。给本片段的 10 条记录，看“本片段描述里的一句”是否比一句不对的句子更容易续写（胜出比例；随机 0.5）：

| 打分 | 对别的源视频的一句 | 对同一源视频另一时刻的一句 | 对最相近的别的视频片段的一句 | 四选一（随机 0.25） |
|---|---|---|---|---|
| Qwen，现有投影层（分数 B，主指标） | 0.893 [0.872, 0.914] | 0.628 [0.575, 0.677] | 0.743 [0.698, 0.786] | 0.493 [0.436, 0.548] |
| WeMM 余弦（句子文字 对 片段向量，不经过 Qwen） | 0.992 [0.983, 0.998] | 0.767 [0.710, 0.819] | 0.922 [0.887, 0.949] | 0.725 [0.670, 0.775] |

- 现有的对齐没有把相近的描述分开。对随机的别的视频，本句胜出 89%（按第一阶段的检查方式是 98%）；对同一视频另一时刻的句子只有 63%，对最相近的别的视频片段的句子 74%。第一阶段的检查（2.104 对 2.580，400 组里 398 组）量的只是容易的那一种。
- 向量里的内容比 Qwen 读出来的多。每一组 WeMM 余弦都高于 Qwen，在“最相近的别的视频片段”上最明显（0.922 对 0.743；只有 WeMM 选对的 128 题，只有 Qwen 选对的 21 题），四选一 0.725 对 0.493。
- 同一视频另一时刻这一组，向量本身也只有 0.767，而且两种打分都随两个片段的相似度下降（最相似的三分之一：Qwen 0.515，WeMM 0.685）。看例子，这一组里不少“不对的句子”对本片段也成立（同一个坐着讲话的人、同一个网站教程的录屏），所以这一组有一部分从内容上就分不出对错；“最相近的别的视频片段”那一组更干净。
- 给了本片段的记录，同一视频另一时刻的句子也变容易了很多：本句平均每个 token 的对数似然提高 1.03，同一视频的句子提高 0.78，最相近的别的视频的句子 0.54，随机的别的视频的句子 0.06。也就是说现在写进去的主要是“这是哪个视频、什么场景”，而不是“这一段具体发生了什么”。
- 加上 ovo-118 的 LoRA，或换成 ovo-122 投影层 + LoRA 一起训的权重，都没有变化（同一视频 0.613 / 0.615，最相近的别的视频 0.705 / 0.715）。
- 转置比较（同一句，用本片段的记录读 对 用别的片段的记录读）：Qwen 0.978 / 0.693 / 0.887（别的视频 / 同一视频另一时刻 / 最相近的别的视频片段），WeMM 0.990 / 0.772 / 0.945。这种比法下 Qwen 与 WeMM 的差距（0.06–0.08）小于“给一个片段、在几句里挑”的比法（0.14–0.18）；选择题的形式是后一种。
- 按事先写定的读法（主指标：现有投影层、分数 B、同一视频另一时刻）：Qwen 0.628 低于 0.70，但同一批题上 WeMM 余弦 0.767，没有到 0.85，也高于 0.70 → “部分”。

## 2 做了什么

- 数据：Vript 验证流 17 条（data/vript/streams.json，split = val），30 个源视频，1,282 个 30 秒片段；其中 1,277 个取得到题，随机取 600 个（种子 124），30 个源视频都有（每个 9–39 题）。片段的 WeMM 向量取自 results/r104/tiles。
- 三种不对的句子：N1 别的源视频的片段的一句（随机）；N2 同一个源视频、相隔至少 2 个片段、与本片段没有共同场景的片段的一句（两片段的 WeMM 余弦平均 0.60，相隔中位数 16 个片段）；N3 别的源视频里 WeMM 向量与本片段最相近的片段的一句（余弦平均 0.49）。都不出现在本片段的描述里，也不来自与本片段重叠的场景。
- Qwen 打分（冻结；写法同第一阶段和 ovo-118 的描述检查）：片段向量 → 投影层 → 8 个软 token，连同起止符共 10 条，从提示前缀状态逐段写出；接描述提示，把候选句子当作描述的开头强制续写。分数 A = 句子每个 token 的平均对数似然；分数 B = A 减去同一句在不给任何片段记录时的值。胜出 = 本句分数严格更高。
- 权重：现有投影层 results/r104/warm/final.pt、不带 LoRA（主行）；加 ovo-118 只训 LoRA 的权重 results/r118/L/final.pt；ovo-122 投影层 + LoRA 一起训 results/r122/PC_100/final.pt。
- 不经过 Qwen 的参照：1,338 句不同的句子用 WeMM-Embedding-2B 的文字一侧编码，与片段的 WeMM 向量取余弦。
- 区间：按 30 个源视频自助抽样（种子 124，5,000 次）。

## 3 提示词（原文）

- Qwen3.5-2B（冻结，bf16，只算强制续写的对数似然，不生成）。描述提示与 m104h.py / m104lib.py 相同（m104lib 的 DP）：聊天模板的 user 轮里，项目固定的开头文字（m38lib 的 TXT0，即提示前缀）之后是换行 + 下面这段，然后是 user 轮结束和助手开头标记（不开思考），直接接候选句子。
  `Describe what happens in this video clip in detail: the people and objects, what they do and in what order, and the setting. Write one paragraph of about 120 words.`
  输入：片段的 10 条键值记录（或不给）；输出：候选句子各 token 的对数似然；结果文件 results/r124/score_<权重>.jsonl；脚本 m124.py。
- WeMM-Embedding-2B 文字一侧（bf16，每批 32 句，单轮 user 对话模板，取最后的 <embedding> 位置；与 m111w.py 的 run_text 相同，即 results/r111/text 用的 ovo-101 模板）。每句的输入文字：
  `Find a video that contains the following visual content: ` + 句子
  输出：2,048 维向量；结果文件 results/r124/wemm_text.npz 和 wemm_text_sents.json；脚本 m124w.py。

## 4 核对

- 别的视频那一组与第一阶段方向一致：转置比较里本片段胜出 587 / 600（第一阶段 398 / 400）。
- 不给片段记录的分数，在读过别的片段之后重算，三套权重的最大差都是 0.000000。
- WeMM 文字编码：同一句单独编码与成批编码的余弦 0.99987。
- 题目生成时核对了每个片段的场景列表与 streams.json 里存的一致（不一致 0 个）。

## 5 局限

- 只有 30 个源视频，区间按视频抽样，宽度 ±0.05 左右。
- 每个片段只取了一句；句子是 Vript 场景描述的原句，同一视频里的句子常常互相成立，“同一视频另一时刻”这一组的上限不是 1。
- WeMM 余弦是对比式匹配，Qwen 的分数是生成式似然，两者不是同一种量；WeMM 一行说明的是“向量里有没有”，不是 Qwen 能达到的上限。
- 分数 B 减去的是句子本身的通顺程度，但不同句子之间仍有差别没消掉：同样对别的视频，在几句里挑是 0.893，转置比较是 0.978。
- 只测了 30 秒片段、单段写入；没有测训练之后会怎样。

## 6 记录

- 事先写定的读法：E/frozen_first_tests.jsonl，sha 55874b2ee24b（2026-11-15T20:16:20 写入，早于作业提交）。
- 文件：m124prep.py、m124.py、m124w.py、m124.slurm、an124.py；results/r124/items.json、score_P1.jsonl、score_L.jsonl、score_PC.jsonl、wemm_text.npz、an124_out.md。
- 台账行：results/r124/_ledger_row.json（未追加到 ledger.csv）；RUNNING.md 对应行已标完成；未提交 git。

## 附：an124.py 输出全文

# ovo-124 汇总（an124.py 输出）

## 1 题目

- 验证流 17 条、源视频 30 个、30 秒片段 1282 个；有合格“本片段句子”且三种不对的句子都能取到的片段 1277 个（5 个片段没有合格句子）；随机取 600 个（种子 124），来自 30 个源视频，每个视频 9–39 个。
- 本片段句子平均 23.62 个 token；来自重叠最多的场景的 559 个；恰好是描述第一句的 226 个。不同的句子共 1338 句。

| 不对的句子 | 平均 token 数 | 长度在 ±30% 内的题数 | 它所在片段与本片段的 WeMM 余弦（平均） | 备注 |
|---|---|---|---|---|
| N1 别的源视频 | 22.38 | 600 / 600 | 0.1937 | 随机 |
| N2 同一源视频的另一时刻 | 22.55 | 600 / 600 | 0.5957 | 相隔片段数中位数 16 |
| N3 WeMM 向量最相近的别的视频片段 | 22.43 | 563 / 600 | 0.4883 | 用的是余弦最高的那个片段的 599 题 |

## 2 主表：给本片段的记录，本片段那句是否比不对的句子更容易（胜出比例 [95% 区间]；两选一随机 0.5，四选一随机 0.25）

| 打分 | 对 N1 别的源视频 | 对 N2 同一源视频另一时刻 | 对 N3 最相近的别的视频片段 | 四选一正确率 | 平均差：本句 − N2 句 |
|---|---|---|---|---|---|
| Qwen 分数 B，现有投影层，不带 LoRA | 0.893 [0.872, 0.914] | 0.628 [0.575, 0.677] | 0.743 [0.698, 0.786] | 0.493 [0.436, 0.548] | +0.2508 |
| Qwen 分数 A，现有投影层，不带 LoRA | 0.855 [0.829, 0.883] | 0.652 [0.612, 0.694] | 0.710 [0.653, 0.768] | 0.502 [0.462, 0.544] | +0.3967 |
| WeMM 余弦（不经过 Qwen） | 0.992 [0.983, 0.998] | 0.767 [0.710, 0.819] | 0.922 [0.887, 0.949] | 0.725 [0.670, 0.775] | +0.1078 |
| Qwen 分数 B，现有投影层 + ovo-118 的 LoRA | 0.878 [0.850, 0.906] | 0.613 [0.569, 0.652] | 0.705 [0.658, 0.756] | 0.457 [0.408, 0.504] | +0.1646 |
| Qwen 分数 A，现有投影层 + ovo-118 的 LoRA | 0.795 [0.758, 0.832] | 0.630 [0.594, 0.672] | 0.687 [0.632, 0.744] | 0.473 [0.433, 0.518] | +0.3105 |
| Qwen 分数 B，ovo-122 投影层 + LoRA 一起训（100% 题） | 0.882 [0.858, 0.906] | 0.615 [0.564, 0.665] | 0.715 [0.666, 0.761] | 0.475 [0.419, 0.529] | +0.2202 |
| Qwen 分数 A，ovo-122 投影层 + LoRA 一起训（100% 题） | 0.838 [0.809, 0.870] | 0.643 [0.600, 0.689] | 0.695 [0.647, 0.747] | 0.488 [0.450, 0.530] | +0.3661 |

（分数 A、B 的单位是每个 token 的对数似然；WeMM 一行是余弦。四选一 = 本句在四句里分数最高。）

各句的平均分数（给本片段的记录读 / 不给任何片段记录读 / 两者之差 = 分数 B）：

| 权重 | 本片段句子 | N1 句 | N2 句 | N3 句 |
|---|---|---|---|---|
| 现有投影层，不带 LoRA | -2.173 / -3.205 / +1.031 | -3.217 / -3.280 / +0.062 | -2.570 / -3.351 / +0.781 | -2.764 / -3.304 / +0.541 |
| 现有投影层 + ovo-118 的 LoRA | -2.162 / -3.205 / +1.043 | -2.845 / -3.280 / +0.434 | -2.473 / -3.351 / +0.878 | -2.591 / -3.304 / +0.713 |
| ovo-122 投影层 + LoRA 一起训（100% 题） | -2.197 / -3.205 / +1.008 | -3.162 / -3.280 / +0.117 | -2.563 / -3.351 / +0.788 | -2.745 / -3.304 / +0.559 |

## 3 转置比较：同一句（本片段那句），用本片段的记录读是否比用别的片段的记录读更容易（同第一阶段的检查；胜出比例 [95% 区间]）

| 打分 | 对 N1 的片段（别的源视频） | 对 N2 的片段（同一源视频另一时刻） | 对 N3 的片段（最相近的别的视频片段） | 四个片段里本片段最高 |
|---|---|---|---|---|
| Qwen 现有投影层，不带 LoRA | 0.978 [0.966, 0.989] | 0.693 [0.639, 0.746] | 0.887 [0.848, 0.924] | 0.622 [0.566, 0.675] |
| WeMM 余弦（不经过 Qwen） | 0.990 [0.983, 0.997] | 0.772 [0.712, 0.831] | 0.945 [0.915, 0.969] | 0.737 [0.674, 0.800] |
| Qwen 现有投影层 + ovo-118 的 LoRA | 0.970 [0.954, 0.984] | 0.698 [0.641, 0.751] | 0.885 [0.850, 0.919] | 0.622 [0.570, 0.670] |
| Qwen ovo-122 投影层 + LoRA 一起训（100% 题） | 0.962 [0.944, 0.978] | 0.665 [0.600, 0.729] | 0.857 [0.816, 0.896] | 0.597 [0.532, 0.660] |

（转置比较里句子相同，“不给片段记录”的分数相同，所以分数 A 和 B 的胜负完全一样。第一阶段当时的检查：整段描述、别的视频的片段，400 组里 398 组本片段更容易。）

## 4 按“本片段与不对句子所在片段的 WeMM 余弦”三等分

### N2 同一源视频的另一时刻

| 打分 | 余弦 0.08–0.48（200 题） | 余弦 0.48–0.70（200 题） | 余弦 0.70–0.98（200 题） |
|---|---|---|---|
| Qwen 分数 B，现有投影层，不带 LoRA：句子比较 | 0.745 [0.665, 0.815] | 0.625 [0.572, 0.684] | 0.515 [0.404, 0.618] |
| Qwen 分数 A，现有投影层，不带 LoRA：句子比较 | 0.720 [0.667, 0.774] | 0.655 [0.588, 0.732] | 0.580 [0.518, 0.658] |
| WeMM 余弦（不经过 Qwen）：句子比较 | 0.870 [0.797, 0.924] | 0.745 [0.676, 0.819] | 0.685 [0.609, 0.757] |
| Qwen 分数 B，现有投影层 + ovo-118 的 LoRA：句子比较 | 0.730 [0.664, 0.788] | 0.570 [0.517, 0.623] | 0.540 [0.459, 0.615] |
| Qwen 分数 B，ovo-122 投影层 + LoRA 一起训（100% 题）：句子比较 | 0.755 [0.678, 0.815] | 0.580 [0.505, 0.651] | 0.510 [0.427, 0.599] |
| Qwen 现有投影层，不带 LoRA：转置比较 | 0.825 [0.776, 0.876] | 0.695 [0.612, 0.775] | 0.560 [0.508, 0.618] |
| WeMM 余弦（不经过 Qwen）：转置比较 | 0.915 [0.871, 0.954] | 0.805 [0.750, 0.860] | 0.595 [0.490, 0.705] |

### N3 WeMM 向量最相近的别的视频片段

| 打分 | 余弦 0.28–0.43（200 题） | 余弦 0.43–0.49（200 题） | 余弦 0.49–0.82（200 题） |
|---|---|---|---|
| Qwen 分数 B，现有投影层，不带 LoRA：句子比较 | 0.805 [0.742, 0.857] | 0.775 [0.699, 0.847] | 0.650 [0.608, 0.705] |
| Qwen 分数 A，现有投影层，不带 LoRA：句子比较 | 0.770 [0.693, 0.837] | 0.700 [0.637, 0.762] | 0.660 [0.541, 0.790] |
| WeMM 余弦（不经过 Qwen）：句子比较 | 0.940 [0.904, 0.972] | 0.940 [0.908, 0.970] | 0.885 [0.804, 0.954] |
| Qwen 分数 B，现有投影层 + ovo-118 的 LoRA：句子比较 | 0.750 [0.665, 0.827] | 0.735 [0.663, 0.815] | 0.630 [0.575, 0.708] |
| Qwen 分数 B，ovo-122 投影层 + LoRA 一起训（100% 题）：句子比较 | 0.770 [0.688, 0.838] | 0.750 [0.668, 0.826] | 0.625 [0.561, 0.699] |
| Qwen 现有投影层，不带 LoRA：转置比较 | 0.915 [0.853, 0.967] | 0.890 [0.848, 0.931] | 0.855 [0.771, 0.929] |
| WeMM 余弦（不经过 Qwen）：转置比较 | 0.960 [0.926, 0.987] | 0.950 [0.915, 0.978] | 0.925 [0.866, 0.984] |

### N1 别的源视频

| 打分 | 余弦 0.00–0.15（201 题） | 余弦 0.15–0.21（199 题） | 余弦 0.21–0.74（200 题） |
|---|---|---|---|
| Qwen 分数 B，现有投影层，不带 LoRA：句子比较 | 0.910 [0.874, 0.945] | 0.884 [0.843, 0.923] | 0.885 [0.847, 0.924] |
| Qwen 分数 A，现有投影层，不带 LoRA：句子比较 | 0.886 [0.838, 0.932] | 0.849 [0.804, 0.895] | 0.830 [0.777, 0.882] |
| WeMM 余弦（不经过 Qwen）：句子比较 | 1.000 [1.000, 1.000] | 0.995 [0.984, 1.000] | 0.980 [0.961, 0.995] |
| Qwen 分数 B，现有投影层 + ovo-118 的 LoRA：句子比较 | 0.905 [0.860, 0.947] | 0.854 [0.809, 0.896] | 0.875 [0.817, 0.927] |
| Qwen 分数 B，ovo-122 投影层 + LoRA 一起训（100% 题）：句子比较 | 0.925 [0.890, 0.957] | 0.864 [0.819, 0.907] | 0.855 [0.802, 0.907] |
| Qwen 现有投影层，不带 LoRA：转置比较 | 0.980 [0.961, 0.995] | 0.975 [0.952, 0.994] | 0.980 [0.962, 0.995] |
| WeMM 余弦（不经过 Qwen）：转置比较 | 1.000 [1.000, 1.000] | 0.980 [0.961, 0.995] | 0.990 [0.974, 1.000] |

## 5 逐题对照：WeMM 余弦 × Qwen 分数 B（现有投影层）

| 不对的句子 | 两边都选对 | 只有 WeMM 对 | 只有 Qwen 对 | 都错 |
|---|---|---|---|---|
| N1 别的源视频 | 534 | 61 | 2 | 3 |
| N2 同一源视频的另一时刻 | 306 | 154 | 71 | 69 |
| N3 WeMM 向量最相近的别的视频片段 | 425 | 128 | 21 | 26 |

## 6 例子：WeMM 选对而 Qwen（分数 B，现有投影层）选错的 N2 题（共 154 题，按题号取前 15 个；题目本身是随机抽的）

- 题 0（视频 4YjkL4CoiNs，本片段从 0 秒起；N2 片段从 1620 秒起，相隔 54 个片段，两片段的 WeMM 余弦 0.50）
  - 本片段句子：The video opens with a bustling street scene; vehicles are parked and people are walking.（分数 B +0.462，A -2.225，不给片段 -2.687；WeMM 余弦 0.307）
  - N2 句子：The video opens with a medium long shot of a person standing in an alleyway, waving towards the camera.（分数 B +0.596，A -1.687，不给片段 -2.284；WeMM 余弦 0.145）
- 题 5（视频 4YjkL4CoiNs，本片段从 330 秒起；N2 片段从 540 秒起，相隔 7 个片段，两片段的 WeMM 余弦 0.76）
  - 本片段句子：In a lush, verdant oasis, two individuals are engaged in a conversation while walking along a narrow irrigation channel.（分数 B +0.689，A -1.797，不给片段 -2.486；WeMM 余弦 0.662）
  - N2 句子：The video clip features an outdoor setting, likely in a rural or agricultural area given the presence of lush vegetation and cultivated plants.（分数 B +1.004，A -1.823，不给片段 -2.827；WeMM 余弦 0.407）
- 题 7（视频 4YjkL4CoiNs，本片段从 510 秒起；N2 片段从 1200 秒起，相隔 23 个片段，两片段的 WeMM 余弦 0.53）
  - 本片段句子：The video shows a man, whose face is not visible, walking along a paved path surrounded by lush greenery and palm trees.（分数 B +0.954，A -1.336，不给片段 -2.289；WeMM 余弦 0.351）
  - N2 句子：In the foreground, there are green leafy plants with pink flowers blooming, possibly indicating a cultivated area within the harsh environment.（分数 B +1.267，A -2.642，不给片段 -3.909；WeMM 余弦 0.213）
- 题 8（视频 2yoUtKLNW-4，本片段从 570 秒起；N2 片段从 390 秒起，相隔 6 个片段，两片段的 WeMM 余弦 0.84）
  - 本片段句子：The video features a voice-over explaining various features of the Wix website builder while showing corresponding screen recordings.（分数 B +0.445，A -2.691，不给片段 -3.135；WeMM 余弦 0.566）
  - N2 句子：The clip shows a computer screen with the WIX website interface open, specifically on an image selection page.（分数 B +1.600，A -2.543，不给片段 -4.143；WeMM 余弦 0.527）
- 题 12（视频 2yoUtKLNW-4，本片段从 780 秒起；N2 片段从 1020 秒起，相隔 8 个片段，两片段的 WeMM 余弦 0.74）
  - 本片段句子：The video showcases a tutorial on navigating and adding services on the Wix platform.（分数 B +1.007，A -3.694，不给片段 -4.702；WeMM 余弦 0.598）
  - N2 句子：The clip shows a computer screen displaying a website editing interface, presumably for a service called Wix.（分数 B +1.739，A -2.105，不给片段 -3.845；WeMM 余弦 0.590）
- 题 13（视频 2yoUtKLNW-4，本片段从 840 秒起；N2 片段从 900 秒起，相隔 2 个片段，两片段的 WeMM 余弦 0.80）
  - 本片段句子：The video displays a laptop screen showing various subscription plan options from WIX, a website building platform.（分数 B +1.534，A -2.357，不给片段 -3.891；WeMM 余弦 0.704）
  - N2 句子：The video is a screen capture tutorial showcasing the mobile editor feature within the WIX website creation platform.（分数 B +1.697，A -2.840，不给片段 -4.537；WeMM 余弦 0.509）
- 题 14（视频 2yoUtKLNW-4，本片段从 870 秒起；N2 片段从 90 秒起，相隔 26 个片段，两片段的 WeMM 余弦 0.76）
  - 本片段句子：The video is a screen capture tutorial showcasing the mobile editor feature within the WIX website creation platform.（分数 B +2.158，A -2.379，不给片段 -4.537；WeMM 余弦 0.656）
  - N2 句子：The clip features a voice-over guiding through the WIX website creation platform's main settings.（分数 B +2.423，A -3.090，不给片段 -5.513；WeMM 余弦 0.580）
- 题 16（视频 2yoUtKLNW-4，本片段从 990 秒起；N2 片段从 870 秒起，相隔 4 个片段，两片段的 WeMM 余弦 0.85）
  - 本片段句子：The video clip appears to be a screencast from a tutorial on using the Wix website builder platform.（分数 B +0.823，A -1.935，不给片段 -2.758；WeMM 余弦 0.598）
  - N2 句子：The video is a screen capture tutorial showcasing the mobile editor feature within the WIX website creation platform.（分数 B +1.529，A -3.008，不给片段 -4.537；WeMM 余弦 0.566）
- 题 25（视频 4LpMK5lmtF0，本片段从 690 秒起；N2 片段从 1020 秒起，相隔 11 个片段，两片段的 WeMM 余弦 0.56）
  - 本片段句子：The video showcases an event called 'Juegos Olímpicos Reñoños 2021', where teams compete in ping pong, aiming for a spot on the winner's podium.（分数 B +0.671，A -3.105，不给片段 -3.776；WeMM 余弦 0.541）
  - N2 句子：The video clip presents a makeshift indoor volleyball game titled 'Juegos Olímpicos Reñoños 2021 - Jornada 3'.（分数 B +1.201，A -3.498，不给片段 -4.699；WeMM 余弦 0.436）
- 题 36（视频 4IvwRb4O84s，本片段从 330 秒起；N2 片段从 30 秒起，相隔 10 个片段，两片段的 WeMM 余弦 0.49）
  - 本片段句子：The clip seems to be from a personal vlog, likely taken in a home setting as evidenced by the bookshelf and casual attire.（分数 B +0.309，A -2.402，不给片段 -2.711；WeMM 余弦 0.380）
  - N2 句子：A person is wearing a white T-shirt with 'The Hundreds' written across the chest in red letters.（分数 B +0.844，A -2.314，不给片段 -3.158；WeMM 余弦 0.210）
- 题 41（视频 1pHmWjsE1go，本片段从 210 秒起；N2 片段从 1320 秒起，相隔 37 个片段，两片段的 WeMM 余弦 0.54）
  - 本片段句子：The video clip starts with two individuals participating in what appears to be a ceremonial engagement or marriage proposal, symbolized by the exchange of a ring.（分数 B +0.530，A -2.269，不给片段 -2.800；WeMM 余弦 0.357）
  - N2 句子：The video features two individuals seated on a bench in what appears to be a lush park setting with greenery and a path leading into the distance.（分数 B +0.620，A -1.535，不给片段 -2.155；WeMM 余弦 0.312）
- 题 48（视频 10PxU7iQoIM，本片段从 0 秒起；N2 片段从 120 秒起，相隔 4 个片段，两片段的 WeMM 余弦 0.89）
  - 本片段句子：The clip features a medium close-up of a man seated, presumably in an indoor setting that resembles a living room.（分数 B +1.178，A -1.583，不给片段 -2.761；WeMM 余弦 0.450）
  - N2 句子：The video clip appears to feature a seated individual wearing a black and white striped shirt.（分数 B +1.937，A -1.375，不给片段 -3.312；WeMM 余弦 0.417）
- 题 53（视频 10PxU7iQoIM，本片段从 180 秒起；N2 片段从 510 秒起，相隔 11 个片段，两片段的 WeMM 余弦 0.92）
  - 本片段句子：The video depicts a seated individual dressed in a horizontally striped shirt of black and grey shades, speaking expressively with hand gestures.（分数 B +0.809，A -2.455，不给片段 -3.264；WeMM 余弦 0.446）
  - N2 句子：The video clip shows an individual seated against a blurred background suggestive of an interior space, likely a room.（分数 B +1.774，A -1.249，不给片段 -3.023；WeMM 余弦 0.363）
- 题 59（视频 10PxU7iQoIM，本片段从 480 秒起；N2 片段从 330 秒起，相隔 5 个片段，两片段的 WeMM 余弦 0.82）
  - 本片段句子：A man is seated in front of a neutral background, which seems to be an indoor setting given the soft lighting.（分数 B +0.565，A -1.973，不给片段 -2.538；WeMM 余弦 0.452）
  - N2 句子：The subject is seated, presumably in an indoor setting indicated by the blurred background which seems to have a bokeh effect from indoor lighting.（分数 B +1.686，A -1.739，不给片段 -3.425；WeMM 余弦 0.357）
- 题 69（视频 1UTvi9TNYBg，本片段从 870 秒起；N2 片段从 690 秒起，相隔 6 个片段，两片段的 WeMM 余弦 0.41）
  - 本片段句子：The video features a colorful animated setting with bright, bold hues.（分数 B +0.888，A -2.301，不给片段 -3.189；WeMM 余弦 0.207）
  - N2 句子：The scene opens in a bright, colorful room with a cheerful ambiance.（分数 B +1.049，A -1.522，不给片段 -2.572；WeMM 余弦 0.170）

## 7 核对

- 现有投影层，不带 LoRA（作业 35113778，NVIDIA L40S，242.5 秒，600 题）：不给片段记录的分数在读过别的片段之后重算，最大差 0.000000。
- 现有投影层 + ovo-118 的 LoRA（作业 35113778，NVIDIA L40S，200.2 秒，600 题）：不给片段记录的分数在读过别的片段之后重算，最大差 0.000000。
- ovo-122 投影层 + LoRA 一起训（100% 题）（作业 35113778，NVIDIA L40S，202.4 秒，600 题）：不给片段记录的分数在读过别的片段之后重算，最大差 0.000000。
- 别的视频那一组的方向（现有投影层）：转置比较里本片段胜出 587 / 600；句子比较（分数 B）本句胜出 536 / 600。第一阶段的检查是 398 / 400。
- WeMM 文字一侧（作业 35113780，NVIDIA L40S）：1338 句、2048 维、44.4 秒；同一句单独编码与成批编码的余弦 0.99987；模板示例：Find a video that contains the following visual content: 'System 1' is associated with 'Gut Reaction', described as fast, emotional, instinctual, and reactive.

## 8 事先写定的读法（E/frozen_first_tests.jsonl，sha 55874b2ee24b）

- 主指标（现有投影层、分数 B、N2 同一源视频另一时刻）：Qwen 胜出比例 0.628 [0.575, 0.677]；同一批题上 WeMM 余弦 0.767 [0.710, 0.819] → 部分

