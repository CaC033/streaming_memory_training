# 跨领域检索：冻结的读者读不出外来条目，别的领域怎么办（2026-11-15）

复查第 5 步，零 GPU，只做文献检索，另加两个登录节点上的 CPU 小统计。本文件：`ovo_bench/analysis_unstuck_20261115/xdomain/cross_domain.md`。

## 0. 与任务说明的偏差（先看）

1. 来源表 77 条里，38 条读了正文片段，35 条只读摘要，4 条是网页检索到的摘要或片段。“读了正文片段”指按关键词在 PDF 文本里取上下文窗口（共提取了 48 篇 PDF 的文本），不是通读；来源表逐篇标注。
2. 这些数字在正文里没找到，表里写“未找到”：xRAG 复述预训练用了多少条、500xCompressor 两个语料的条数、CCM 训练集规模、MA-LMM 的语言模型是否冻结、Flamingo 的 LTIP 数量。
3. 神经科学、通信理论、信息检索三个领域只读了摘要或网页检索到的摘要；互补学习系统（McClelland 1995）在 Semantic Scholar 没有摘要，所以没有引用它的内容。
4. 2606.10572 的 PDF 文本提取失败，只用摘要。
5. “以前做过没有”的核对只查了 ledger.csv 的关键词和项目记忆，没有逐份读报告。
6. 超出“只做文献”的一处：在 Spartan 登录节点跑了两个 CPU 统计（片段描述有几句、由几个镜头描述拼成），脚本和输出都在本目录，没有改动任何已有文件。
7. 论文发表处取自 Semantic Scholar 记录，可能滞后；任务说明里给的项目数字（82、122、182 等）没有重算。
8. Semantic Scholar 当天共 43 次请求尝试；没有用 OpenAlex（项目没有 key）。

## 1. 几个词

- **读者**：权重冻结的答题模型（只允许小适配器）。
- **原生条目**：读者自己看视频时写进记忆的条目，用的是读者自己的编码。
- **外来条目**：第二个编码器把每 30 秒压成一个向量，翻译器（投影层）再把它变成 8 个读者格式的条目。
- **三个失败**（数字出自任务说明）：(1) 只给对的那一段的 8 个外来条目，读者答对 82 题，训练写入侧适配器后 122 题，而第二个编码器自己比相似度能对 182 题；读出来的主要是“这是哪个视频/场景”。(2) 约 50 段同时在场时，读者的注意力不按内容挑段（对的那段只拿到均匀份额的 0.87–1.07 倍）。(3) 和原生条目放进同一个归一化时，外来条目在前几层拿走 0.69–0.89 的注意力，原生条目从约 0.1 掉到约 0.01。

## 2. 结论先行

1. **“读者冻结 + 第二个编码器写少量向量 + 读得出细节”在查到的系统里没有小数据的先例。** 读者保持冻结的系统，要么让读者自己写记忆（kNN-LM、Memorizing/Extended Mind Transformers、ReKV、StreamMem、ICAE、500xCompressor），要么配对数据在 10^5–10^9 量级（xRAG、ARC-Encoder、C2C、AzeroS、BLIP-2、Flamingo）。由第二个编码器写摘要的长视频系统（VideoStreaming、Flash-VStream）都在第二阶段放开了语言模型。我们是 1.16 万对描述 + 2,221 道题，比它们少 1.5–5 个数量级。这是基于约 20 个系统的归纳，属于暂定结论。
2. **但“只加同一种配对数据”不够。** xRAG 在约 100 万条指令数据上训练后，别人复查仍发现它的单个 token 主要带“主题”，日期和数字丢得最多（2503.19114）；LLaVA 式投影层对齐用 10–20% 的数据就到头，学到的只是粗对齐（2610.18598）。补细节靠的是把训练目标切细（每个条目负责一句 / 一个小片段），不是把同一个目标的数据堆多。
3. **“外来条目抢注意力”是已知现象，原因在训练目标和打分尺度。** 用“完整重建”目标训练出的压缩向量会吸走注意力并让模型看不到别的内容（2602.15856；2607.21231 测到 20–60%）；前缀类条目和正文共用一个归一化本身就有此消彼长（2506.13674）。别人的做法是把外来内容移出共享归一化（Flamingo 的零初始门控交叉注意力、LLaMA-Adapter、PrefixMemory）或作为残差加到读者已有的条目上（Cache-to-Cache）。
4. **“外来条目不能按内容寻址”在别的领域的标准解法是：索引和内容分开。** 海马索引理论、键值记忆网络、Landmark Attention 都让“找”走一套读者本来就会用的键，“内容”另存。对应到我们：让原生条目当索引，外来条目只当内容。项目里已有一条支持前提的记录：问题的注意力能在原生条目里定位证据（ovo-32，AUROC 0.731，证据前后 4 秒 0.795；5 个视频 65 题；按台账写的 8 层 × 16 头看不是 2B 模型）。
5. **E 和读者同源这一点还没被利用。** 同一家族的两个模型，键值之间有很强的线性关系：一篇 2026 年的工作用 500 条序列做闭式岭回归，6 对模型里 4 对保留了 73–98% 的准确率（2608.03893）。我们现在是从一个汇总向量从头学翻译，等于放弃了这层关系。

## 3. A 部分：三个失败在别的领域怎么处理

每条：来源 → 做法 → 证据 → 迁移到这里要成立的前提。

### 失败 1：冻结的读者从少量外来向量里读细节

| 领域 | 来源 | 做法（一两句） | 报告的证据 | 迁移前提 |
|---|---|---|---|---|
| 检索增强的语言模型 | xRAG [arXiv 2405.13792](https://arxiv.org/abs/2405.13792) | 检索向量经一个小桥接层变成 1 个 token；检索器和语言模型都冻结。两步：先让模型从这个 token 复述原文，再在问答数据上训练，并向“读原文的自己”做蒸馏。 | 指令数据约 100 万条（表 4：955k）。Mistral-7b 四个数据集平均 44.58；去掉第二步 37.87；去掉复述预训练 38.95；去掉蒸馏 41.49；去掉普通语言模型损失 43.02。作者写明微调时蒸馏比语言模型损失重要，只用语言模型损失会过度依赖上下文。 | 有“读原文的老师”。我们的老师只能读文字描述，不能读原画面（后者用户已否定）。 |
| 同上，复查 | [arXiv 2503.19114](https://arxiv.org/abs/2503.19114)（EMNLP Findings 2025） | 用重建和实体保留率检查压缩 token 里到底有什么；然后把 xRAG 改成按句子预训练 + 每句一个 token。 | 原版重建 BERTScore F1 平均 0.66；token 主要带主题，日期和数字保留最差。改细粒度后下游最多 +23%，保留的实体 2.7 倍。目标模型不经再训练读不了多个 xRAG token（每句一个时重建掉 20–30 点）。 | 训练描述能切成小单元。**已核对**：我们的 30 秒描述中位数 7 句，99.1% 至少 4 句；82% 由 2 个以上镜头描述拼成（本目录 probe 输出）。 |
| 语言模型上下文压缩 | ICAE [arXiv 2307.06945](https://arxiv.org/abs/2307.06945) | 编码器 = 同一个语言模型加 LoRA，把长文压成记忆槽；解码器 = 原模型不动。先在大语料上做自编码 + 续写预训练，再在 24 万条指令数据上微调。 | 128 个槽，预训练对不预训练：胜 60.4% / 负 9.5% / 平 30.1%。 | 写的一方就是读者自己（加 LoRA）。与我们“第二个编码器写”不同。 |
| 同上 | 500xCompressor [arXiv 2408.03094](https://arxiv.org/abs/2408.03094) | 同 ICAE 结构，但交给解码器的是压缩 token 的逐层键值，不是输入层向量。 | 保留未压缩能力的 62.26–72.89%；高压缩比下键值明显好于输入层向量。 | 写入方能产生逐层键值，即写入方是读者本身或同源模型。 |
| 同上 | ARC-Encoder [arXiv 2510.20535](https://arxiv.org/abs/2510.20535) | 独立编码器输出连续向量，直接替换解码器的输入 token 向量；解码器可冻结。 | 预训练约 26 亿 token。比起不预训练直接微调：预训练 2 万步平均 +16 分，8 万步 +19 分；不微调时解码器用不上压缩内容。重建任务占 20–50% 最好，100% 反而差（37.5 对 41.6）。 | 数据量。也提示“全部用重建/描述目标”不是最优。 |
| 同上 | LCLM [arXiv 2606.09659](https://arxiv.org/abs/2606.09659) | 0.6B 编码器 + 4B 解码器；先只训适配器，再训编码器，最后放开解码器。 | 近 4,000 亿 token 持续预训练。 | 读者最后被放开，不满足我们的约束；只说明规模。 |
| 向量反演 | Vec2Text [arXiv 2310.06816](https://arxiv.org/abs/2310.06816) | 从一个文本向量还原原文：一次生成只得大意；改成“生成 → 用编码器重新编码 → 和目标向量比 → 修正”的多步闭环。 | 32 个 token 的输入：一次生成 BLEU 31.9、完全一致 0%；50 步加束搜索 BLEU 97.3、完全一致 92%。 | 写入时可以反复调用第二个编码器（写入时允许，答题时不允许）。 |
| 向量容量 | Cramming [arXiv 2502.13063](https://arxiv.org/abs/2502.13063)；Progressive Cramming [arXiv 2607.21231](https://arxiv.org/abs/2607.21231) | 不用编码器，对每个样本直接优化一个输入向量，让冻结的模型还原整段文字。 | 一个向量最多装 1,568 个 token。后续工作发现这种向量是“脆的操纵”而不是可迁移的语义：加进上下文后选择题掉分、生成几乎崩溃，并成为注意力吸盘。 | 说明瓶颈不在读者输入向量的容量，而在怎么写；也说明“能重建”不等于“能用来答题”。 |
| 视觉语言模型的桥接层 | LLaVA [arXiv 2304.08485](https://arxiv.org/abs/2304.08485)；重新检查 [arXiv 2610.18598](https://arxiv.org/abs/2610.18598) | 第一步只训投影矩阵（59.5 万对图文，视觉编码器和语言模型冻结）；第二步放开语言模型。 | 重新检查：只用 10–20% 的 55.8 万对齐数据，下游表现就接近用全量；不同数据训出的投影层可以线性插值。结论是这一步只做粗对齐。 | 我们的翻译器训练正是这一步。按这篇，描述数据从 1.16 万加到 2.9 万，能缓解过拟合，但不会自己带来细节。 |
| 同上 | 重采样器探测 [arXiv 2404.13594](https://arxiv.org/abs/2404.13594)（仅摘要） | 用探测分类器看重采样器输出里有没有空间信息。 | 冻结的重采样器输出里基本没有；和分类器一起训练就有。作者结论：压缩口装得下，但预训练目标要明确要求它。 | 同“目标要切细”。 |
| 同上 | BLIP-2 [arXiv 2301.12597](https://arxiv.org/abs/2301.12597)；Flamingo [arXiv 2204.14198](https://arxiv.org/abs/2204.14198) | 两端冻结，中间训一个查询变换器 / 重采样器 + 门控交叉注意力。 | BLIP-2：1.29 亿张图。Flamingo：18 亿图文对 + 4,300 万网页 + 2,700 万短视频。 | 数据量。输入是 token 网格，不是一个汇总向量。 |
| 语音接冻结语言模型 | SLAM-ASR [arXiv 2402.08846](https://arxiv.org/abs/2402.08846)；AzeroS [arXiv 2601.06086](https://arxiv.org/abs/2601.06086)（仅摘要） | 语音编码器和语言模型都冻结，只训投影层。AzeroS 的监督信号由冻结的语言模型读“语音的文字版”自己生成，不用任务指令。 | SLAM-ASR：能力在 1 个 epoch 内（约 1.2 万步）“突然出现”，编码器越强出现越早。AzeroS：约 2.5 万小时带转写语音 + 3,000 小时副语言标注，两个投影层各 2,380 万参数。 | 输入是逐帧序列，不是汇总向量。我们的翻译器 1,000 步后就过拟合，可能还没到“出现”的那一步。 |
| 模型拼接 / 同源模型 | 模型拼接 [arXiv 2106.07682](https://arxiv.org/abs/2106.07682)（仅摘要）；同家族键值迁移 [arXiv 2608.03893](https://arxiv.org/abs/2608.03893)；KV-Lingo [arXiv 2609.32610](https://arxiv.org/abs/2609.32610)（仅摘要）；BridgeKV [arXiv 2611.11761](https://arxiv.org/abs/2611.11761)（仅摘要）；Cache-to-Cache [arXiv 2510.03215](https://arxiv.org/abs/2510.03215) | 两个冻结模型之间加一个简单可训练层就能接上；同家族模型的逐层键值之间有线性关系，可以用闭式回归或蒸馏学到。 | 2608.03893：500 条 1,024 token 的序列做岭回归；Qwen3 14B→32B，一个源层解释目标键方差的 56%、值的 32%，多层 79% / 65%；6 对里 4 对保留 73–98% 准确率，2 对明显变差。C2C：两个模型都冻结，融合器在 50 万条样本上训练。 | 第二个编码器和读者同源（项目记录：WeMM-Embedding-2B 由 Qwen3.5-2B 微调而来，本次未再核对），并且写入时取它的逐层状态而不是只取汇总向量。 |
| 脑机接口 | Sadtler 等 2014 [doi:10.1038/nature13665](https://doi.org/10.1038/nature13665)；Busch 等 2026 [doi:10.1038/s41593-026-02311-2](https://doi.org/10.1038/s41593-026-02311-2)（仅摘要） | 改变“神经活动 → 光标”的映射，看猴子 / 人能不能学会。 | 新映射落在原有活动模式的低维子空间内：很快学会；落在子空间外：学不会或很慢。 | 读者相当于冻结的皮层。外来条目的键和值要落在原生条目占据的子空间里，读者才可能马上会读。 |
| 感觉假体 | Choi 等 2016 [doi:10.1088/1741-2560/13/5/056007](https://doi.org/10.1088/1741-2560/13/5/056007)；George 等 2019 [doi:10.1126/scirobotics.aax2352](https://doi.org/10.1126/scirobotics.aax2352)（仅摘要） | 先建“刺激 → 下游反应”的模型，再优化刺激，让它引出的反应尽量像自然触觉引出的反应。 | 优化后的刺激在大鼠皮层引出的反应与自然刺激高度相似，压力和位置信息都保住；仿生反馈让受试者辨认物体更快。 | 训练翻译器时的目标是“读者内部的反应像读原生内容时那样”，不只是最后的答案或描述。 |
| 通信理论 | 失配解码综述 [arXiv 2003.11694](https://arxiv.org/abs/2003.11694)；解码前处理 [arXiv 2406.17476](https://arxiv.org/abs/2406.17476)（均仅摘要） | 解码器固定不可优化时，可达速率由码本设计和解码前的处理决定。 | 逐符号的解码前处理函数能让几乎任何固定度量下都有正速率。 | 只是定性对应：解码器固定时，该调的是发送端的码和进入解码器之前的那一步映射。 |

### 失败 2：外来条目不能被读者自己的查询按内容找到

| 领域 | 来源 | 做法 | 证据 | 迁移前提 |
|---|---|---|---|---|
| 外部记忆的语言模型 | kNN-LM [arXiv 1911.00172](https://arxiv.org/abs/1911.00172)；Memorizing Transformers [arXiv 2203.08913](https://arxiv.org/abs/2203.08913)；Extended Mind [arXiv 2406.02332](https://arxiv.org/abs/2406.02332)；Unlimiformer [arXiv 2305.01625](https://arxiv.org/abs/2305.01625)（仅摘要）；LongMem [arXiv 2306.07174](https://arxiv.org/abs/2306.07174) | 记忆里的键就是读者自己算出来的内部状态，查询也是读者自己的，所以天然可寻址。 | kNN-LM 不训练就把困惑度从基线降 2.9 到 15.79。Extended Mind：不微调即可用检索到的键值，且要在大多数层都检索才好。Memorizing Transformers 记忆加到 26.2 万 token 仍有提升；记忆不反传梯度；为减轻旧键过时，对键和查询做归一化。 | 键由读者自己对“原生内容”算出。外来条目的键是读者对软 token 算出来的，这一条不成立——这正是失败 2。 |
| 同上 | Landmark Attention [arXiv 2305.16300](https://arxiv.org/abs/2305.16300)（NeurIPS 2023） | 每块内容配一个地标 token；分组归一化：块内条目的权重 = 对地标的注意力 × 块内归一化。检索直接由注意力完成。 | 与 Transformer-XL 表现相当而每步取的 token 少得多；微调 LLaMA-7B 后上下文到 3.2 万以上。 | 原文要训练整个模型。我们不能动读者，所以地标只能用读者已经会找的东西（原生条目）来当。 |
| 同上 | Focused Transformer [arXiv 2307.03170](https://arxiv.org/abs/2307.03170) | 指出“干扰问题”：文档一多，不相关的键和相关的键重叠。训练时故意把别的文档的键放进来当负例，重塑键空间。 | 微调 3B / 7B 模型后可用上下文变长。 | 也要训练读者的注意力层；可借的是“负例来自别的视频的条目”这一做法，作用在翻译器上。 |
| 读者自带的检索头 | 检索头 [arXiv 2404.15574](https://arxiv.org/abs/2404.15574)（ICLR）；多模态检索头 [arXiv 2610.32411](https://arxiv.org/abs/2610.32411)（仅摘要） | 长上下文里负责“找”的是少量注意力头（不到 5%），预训练时就有。新增模态后仍是同一批头。 | LLaMA-2 7B 80K 的找针测试：屏蔽前 20 个检索头准确率 63.6，屏蔽 20 个随机头 94.7。 | 外来条目的键要落进这些头的键子空间；可先量外来条目在这些头上的得分。 |
| 记忆网络 | 键值记忆网络 [arXiv 1606.03126](https://arxiv.org/abs/1606.03126)（仅摘要） | 寻址用一种编码（键），输出用另一种编码（值）。 | 在三种知识来源上缩小了差距。 | 允许“找”和“内容”来自不同来源。 |
| 神经科学 | 海马索引理论：Teyler 与 DiScenna 1986 [doi:10.1037//0735-7044.100.2.147](https://doi.org/10.1037//0735-7044.100.2.147)；Teyler 与 Rudy 2007 [doi:10.1002/hipo.20350](https://doi.org/10.1002/hipo.20350)（网页摘要）；Goode 等 2020 [doi:10.1016/j.neuron.2020.07.011](https://doi.org/10.1016/j.neuron.2020.07.011)；Horner 等 2015 [doi:10.1038/ncomms8462](https://doi.org/10.1038/ncomms8462) | 海马不存内容，只存一个指向皮层各区活动模式的索引；部分线索激活索引，索引再把整件事在皮层各区重新激活。 | Horner：提取一对关联时，同一事件里与任务无关的元素对应的皮层活动也被重新激活，程度与海马活动相关。 | 两套条目能对上同一段时间：原生条目带时间来源（项目里每个原生条目都记了来源秒）。 |
| 检索系统升级 | 向后兼容表示 [arXiv 2003.11942](https://arxiv.org/abs/2003.11942)（CVPR 2020）；跨模态版 [arXiv 2405.14715](https://arxiv.org/abs/2405.14715)（均仅摘要） | 新模型的向量要能直接和旧模型的向量比较，这样旧索引不用重算。跨模态版是加一个投影模块把新模型的向量映到旧模型的空间，先只用文本预训练以减少所需图文对。 | 人脸识别上做到兼容且不掉精度。 | 把“旧模型”换成读者的查询空间：训练目标直接是“读者的查询 · 外来条目的键”能排对，而不是先学描述再指望键自己对齐。 |
| 读者教检索器 | FiD 蒸馏 [arXiv 2012.04584](https://arxiv.org/abs/2012.04584)；Promptagator [arXiv 2209.11755](https://arxiv.org/abs/2209.11755)（均仅摘要） | 用读者的注意力分数当检索器的标签；或用语言模型给每个文档生成查询来造训练对。 | 不需要人工标注的查询-文档对。 | 给我们的启示是数据来源：寻址训练不必用 2,221 道题，可以用描述或自生成的问句造出 10^4–10^5 对。 |
| 单向量检索的上限 | [arXiv 2508.21038](https://arxiv.org/abs/2508.21038)（仅摘要） | 证明单向量检索能返回的 top-k 组合数受维数限制。 | 很简单的查询也会碰到上限。 | 提醒：E 的 182 题是“给了候选再比对”得到的，不等于向量里的内容都能被生成式地读出来。 |

### 失败 3：外来条目和原生条目同场时抢走注意力

| 领域 | 来源 | 做法 | 证据 | 迁移前提 |
|---|---|---|---|---|
| 压缩上下文 | [arXiv 2602.15856](https://arxiv.org/abs/2602.15856)（WWW） | 指出“完整压缩”训练任务本身让压缩向量吸走注意力，模型看不到指令。改成按问题挑信息的编码器。 | 完整压缩下模型注意力集中在压缩向量上，忽视指令 token。 | 我们的翻译器正是用“描述整段”训练的。编码器按问题挑信息这一步我们用不了（写入时不知道问题）。 |
| 同上 | Progressive Cramming [arXiv 2607.21231](https://arxiv.org/abs/2607.21231) | 注意力屏蔽实验。 | 压缩向量在中间层拿走 20–60% 注意力；屏蔽实验说明这是能力损坏的表现而非原因，损坏来自前几层的交互。 | 只压注意力份额不一定解决问题。 |
| 前缀微调 | Petrov 等 [arXiv 2310.19698](https://arxiv.org/abs/2310.19698)（ICLR 2024）；PrefixMemory [arXiv 2506.13674](https://arxiv.org/abs/2506.13674) | 理论：前缀不能改变正文内部的相对注意力，只能给注意力层的输出加一个偏置；所以只能唤起已有技能。后者：前缀和正文共用归一化项导致此消彼长，把前缀模块移出注意力头。 | 前缀长则模型被前缀主导，输入长则前缀失效。 | 与我们的观察一致：分开归一化 + 门后无害但也没有内容。要有内容，条目必须靠键被查询选中，而不是靠整体份额。 |
| 并行编码的上下文 | 注意力熵 [arXiv 2412.16545](https://arxiv.org/abs/2412.16545)（ACL） | 各段分别编码再拼接，冻结模型的注意力熵异常高；同时注意力打分的尺度和键的范数也异常。加注意力吸盘 token 和选择机制降熵。 | 两种办法都缩小了与整段编码的差距。 | 我们的外来条目每段单独写入，属于并行编码；键范数和打分尺度是否异常可以直接量。 |
| 视觉语言模型的注意力 | 视觉注意力吸盘 [arXiv 2503.03321](https://arxiv.org/abs/2503.03321)（ICLR 2025）；分层吸盘门控 [arXiv 2604.03316](https://arxiv.org/abs/2604.03316)；文本主导 [arXiv 2508.10552](https://arxiv.org/abs/2508.10552)（后两篇仅摘要） | 吸盘 token 由少数隐状态维度的超大激活造成，删掉不影响表现；把它们的注意力重新分给别的视觉 token。后者：吸盘带的是全局场景信息，占主导时压掉局部细节；按层学一个门来调。 | 重新分配后多类任务提升；吸盘门控在骨干冻结下训练。 | 我们的外来条目读出来的正是“哪个场景”，与“吸盘 = 全局先验”一致。 |
| 门控旁路 | Flamingo [arXiv 2204.14198](https://arxiv.org/abs/2204.14198)；LLaMA-Adapter [arXiv 2303.16199](https://arxiv.org/abs/2303.16199)；Cache-to-Cache [arXiv 2510.03215](https://arxiv.org/abs/2510.03215)（ICLR 2026） | 外来内容走单独的注意力，输出乘一个从 0 开始的门再加回；C2C 则把外来模型的键值经融合器作为残差加到读者自己的键值上，再过一个门。 | Flamingo 初始时与原模型输出完全一样。C2C 明确说残差是为了不覆盖接收方原有信息。 | 项目已用过零初始门（无害、无内容）。没用过的是 C2C 式“加到原生条目上”，它不增加条目，所以不存在抢份额。 |
| 混合索引 | 模态间隙 [arXiv 2609.36101](https://arxiv.org/abs/2609.36101)（仅摘要）；联邦检索结果合并（Si 与 Callan 2003；Shokouhi 与 Zobel 2009，网页检索） | 图文向量之间的均值差几乎是一个方向；在图文混合检索里这个方向把候选按模态排序，去掉它能改善跨模态排序。联邦检索：不同库的分数不可比，先用回归映到统一尺度再合并。 | 一个方向占均值差平方范数的 94.4–99.9%。 | 我们的外来条目有很大的公共分量（项目记录 0.74–0.82）。在键这一侧去掉公共方向或做按头的分数校准，是零训练的对应做法。 |

## 4. B 部分：数据规模与读者是否冻结（逐个核对）

| 方法 | 检索到 | 谁写记忆 | 读者是否冻结 | 训练数据规模 | 读到的程度 |
|---|---|---|---|---|---|
| xRAG [arXiv 2405.13792](https://arxiv.org/abs/2405.13792) | 是 | 第二个编码器（检索模型），1 个向量 | 冻结，只训桥接层 | 复述预训练条数未找到；指令数据 955k | 正文片段 |
| ICAE [arXiv 2307.06945](https://arxiv.org/abs/2307.06945) | 是 | 读者自己 + LoRA | 解码端冻结 | Pile 预训练（条数未写）；24 万指令 | 正文片段 |
| 500xCompressor [arXiv 2408.03094](https://arxiv.org/abs/2408.03094) | 是 | 读者自己 + LoRA，交键值 | 解码端冻结 | 论文摘要语料 + 问答语料，条数未找到 | 正文片段 |
| Gist tokens [arXiv 2304.08467](https://arxiv.org/abs/2304.08467) | 是 | 读者自己 | **不冻结**（整模型指令微调时改注意力掩码） | 130,321 条 | 正文片段 |
| AutoCompressors [arXiv 2305.14788](https://arxiv.org/abs/2305.14788) | 是 | 读者自己 | OPT 版整模型微调；Llama-2 版冻结主体，只训摘要 token 向量和注意力 LoRA | 20 亿 token；Llama-2 版 150 亿 token | 正文片段 |
| CCM [arXiv 2312.03414](https://arxiv.org/abs/2312.03414) | 是 | 读者自己 + 条件 LoRA | 主体冻结 | 未找到 | 正文片段 |
| BLIP-2 [arXiv 2301.12597](https://arxiv.org/abs/2301.12597) | 是 | 第二个编码器 + 查询变换器 | 冻结 | 1.29 亿张图 | 正文片段 |
| Flamingo [arXiv 2204.14198](https://arxiv.org/abs/2204.14198) | 是 | 第二个编码器 + 重采样器 | 冻结；新加门控交叉注意力层 | 18 亿图文对 + 4,300 万网页 + 2,700 万视频 | 正文片段 |
| kNN-LM [arXiv 1911.00172](https://arxiv.org/abs/1911.00172) | 是 | 读者自己的隐状态 | 冻结，不训练 | 0 | 正文片段 |
| Memorizing Transformers [arXiv 2203.08913](https://arxiv.org/abs/2203.08913) | 是 | 读者自己的键值 | **不冻结**（从头训 50 万步，或微调 2 万步适应更大记忆） | 语言模型语料 | 正文片段 |
| Extended Mind [arXiv 2406.02332](https://arxiv.org/abs/2406.02332) | 是 | 读者自己的键值 | 冻结，不训练 | 0 | 正文片段 |
| LongMem [arXiv 2306.07174](https://arxiv.org/abs/2306.07174) | 是 | 冻结的主干写键值 | 主干冻结；另训一个旁路网络负责找和读 | 未取 | 正文片段 |
| CEPE [arXiv 2402.16617](https://arxiv.org/abs/2402.16617) | 是 | 小编码器 | 解码器冻结；插入交叉注意力层 | 语料 RedPajama，用量未取 | 正文片段 |
| LLaVA [arXiv 2304.08485](https://arxiv.org/abs/2304.08485) | 是 | 视觉编码器 token 网格 | 第一步冻结；第二步**放开** | 59.5 万 + 15.8 万 | 正文片段 |
| VideoStreaming [arXiv 2405.16009](https://arxiv.org/abs/2405.16009) | 是 | 小语言模型（Phi-2）逐段写摘要 token | 第二阶段连同大语言模型一起训 | 79 万描述 + 76.3 万指令，再加长视频问答 | 正文片段 |
| Flash-VStream [arXiv 2406.08085](https://arxiv.org/abs/2406.08085) | 是 | 视觉编码器特征经记忆模块 | 仅第一阶段冻结 | 55.8 万 + 23.2 万描述；66.5 万 + 9.8 万问答 | 正文片段 |
| MA-LMM [arXiv 2404.05726](https://arxiv.org/abs/2404.05726) | 是 | 记忆库（把最相似的相邻帧特征平均，使长度不随视频增长） | 未找到 | 未取 | 正文片段 |
| Video-XL [arXiv 2409.14485](https://arxiv.org/abs/2409.14485) | 是 | 语言模型自己写摘要 token 的键值 | **不冻结**（视觉编码器、投影层、语言模型全放开） | 未取 | 正文片段 |
| ReKV [arXiv 2503.00540](https://arxiv.org/abs/2503.00540)；StreamMem [arXiv 2508.15717](https://arxiv.org/abs/2508.15717) | 是 | 语言模型自己的键值 | ReKV 不训练；StreamMem 摘要未写明 | ReKV 为 0 | 仅摘要 |
| ARC-Encoder [arXiv 2510.20535](https://arxiv.org/abs/2510.20535) | 是 | 独立编码器 | 可冻结 | 约 26 亿 token | 正文片段 |
| Cache-to-Cache [arXiv 2510.03215](https://arxiv.org/abs/2510.03215) | 是 | 另一个语言模型的键值 | 冻结 | 50 万条 | 正文片段 |
| 同家族键值迁移 [arXiv 2608.03893](https://arxiv.org/abs/2608.03893) | 是 | 同家族另一模型的键值 | 冻结 | 500 条序列（闭式解） | 正文片段 |
| Vector-ICL [arXiv 2410.05629](https://arxiv.org/abs/2410.05629) | 是 | 黑盒编码器的单个向量 | 冻结，只训投影层 | WikiText-103（1 亿多 token） | 正文片段 |
| SLAM-ASR [arXiv 2402.08846](https://arxiv.org/abs/2402.08846) | 是 | 语音编码器逐帧 | 冻结，只训线性投影 | LibriSpeech；约 1.2 万步出现能力 | 正文片段 |
| AzeroS [arXiv 2601.06086](https://arxiv.org/abs/2601.06086) | 是 | 语音编码器 | 冻结 | 约 2.8 万小时 | 仅摘要 |
| PISCO [arXiv 2501.16075](https://arxiv.org/abs/2501.16075) | 是 | 读者自己 + LoRA | 摘要称 48 小时微调 7–10B 模型；解码端是否冻结未在片段中核实 | 45.3 万问题，无预训练 | 正文片段 |
| **我们** | — | 第二个编码器，1 个向量 → 8 个条目 | 冻结 | 1.16 万对描述；2,221 道题 | 任务说明 |

读表的三点：

1. 读者冻结且不需要训练的，全部是读者自己写记忆。
2. 读者冻结、由别的编码器写的，最小的数据规模是：同家族键值线性映射 500 条序列（但那是逐 token 的键值，不是汇总向量）；其次 C2C 50 万条、xRAG 约 100 万条、Vector-ICL 1 亿 token。
3. 长视频里由第二个编码器或小模型写摘要的（VideoStreaming、Flash-VStream），都训练了大语言模型。没有查到“第二个编码器写摘要 + 大语言模型全程冻结”的长视频系统；这是基于本次检索的暂定结论。

## 5. C 部分：与我们吻合的负面结果和已知失败

| 我们的现象 | 文献里的对应 | 别人怎么处理 |
|---|---|---|
| 外来条目读出来的是“哪个视频/场景”，不是里面发生了什么（本段描述 +1.03，同视频别的时刻 +0.78 nat/token） | xRAG 的 token 主要带主题，日期、数字保留最差（2503.19114）；压缩 token 的三种丢失：段开头处丢、意外的细节丢、需要精确回忆时中途出错（2412.17483，ACL 2025）；重采样器输出里缺空间信息（2404.13594） | 按句子预训练 + 每句一个 token（+23%，实体 2.7 倍）；细粒度自编码：每个压缩 token 负责一小段原文，配一个单层弱解码器（2412.17483）；预训练目标里加入要求细节的任务 |
| 外来条目在前几层拿走 0.69–0.89 注意力 | 完整压缩训练使压缩向量吸走注意力（2602.15856）；压缩向量在中间层占 20–60%（2607.21231）；视觉吸盘 token 带全局先验、压掉局部细节（2503.03321，2604.03316）；并行编码使注意力熵、打分尺度、键范数异常（2412.16545） | 把注意力从吸盘重新分给别的 token；按层学门；加专用吸盘 token；改训练目标（不做完整重建）；把前缀移出共享归一化（2506.13674） |
| 翻译器输出挤向一个公共方向（公共分量 0.74–0.82） | 对比模型里图文均值差几乎是秩一方向，混合检索时按模态排序（2609.36101）；多模态语言模型里感知 token 与文字 token 在内部明显可分、不存在完全翻译（2405.16700，仅摘要） | 去掉该方向（对跨模态排序有益，对别的读法可能有害，所以只在“找”的一侧做）；结构上让视觉向量变成一张可学向量表的概率组合，与文字向量的生成方式一致（Ovis，2405.20797） |
| 学出来的寻址记住 2,221 道题、不迁移（训练 0.93，验证 0.06–0.18） | 前缀类方法不能学需要新注意力模式的任务（2310.19698）；Landmark、Focused Transformer 学寻址都训练了读者本身并用语言模型规模的数据 | 不学新的寻址，改用读者已有的寻址（自己的键、检索头）；或用自生成查询把寻址训练对扩到 10^4 以上（Promptagator 思路） |
| 分开归一化 + 门：无害但没有内容 | Petrov 等：前缀只能给注意力输出加偏置 | 残差加到读者已有条目上（C2C）；或让门依赖查询 |
| 读者自己的低频第二遍也是“单用有用、和原生条目并用多余” | 500xCompressor、ICAE、Video-XL 的摘要 token 都是替代原文而不是和原文并存；没有查到“压缩条目与未压缩条目并存仍有增益”的专门证据 | 未找到直接对应的处理办法 |

## 6. D 部分：可迁移的原则和各自最便宜的检验

下面每条的“以前做过没有”只查了 ledger.csv 关键词和项目记忆。需要 GPU 的检验只写成建议，没有运行。

### 原则 1：细节来自把训练目标切细，不是同一目标下加数据
- 来源：2503.19114；2412.17483；2404.13594；2610.18598；ARC-Encoder（重建占比 20–50% 最好）。
- 对应：现在 8 个条目一起负责整段约 7 句的描述，最省力的解是 8 个都说“这是什么场景”。改成每个条目只负责一个子单元（一句，或 30 秒内的一个镜头描述），并且只让它解这一句。
- 已核对的前提（CPU，本目录 `probe_desc_sentences.out`、`probe_desc_clips.out`）：训练集 29,054 个 30 秒段的描述，句数中位数 7（10% 分位 5，90% 分位 9），99.1% 至少 4 句；每段由中位数 4 个镜头描述拼成，82% 至少 2 个。数据已经够切，不用新数据。
- 最便宜的检验：只训翻译器，其余同 ovo-104。对照 = 现有目标。看两样：验证集上“本段句子比同视频别的时刻的句子更容易”的比例（现为 0.628，ovo-124），以及只给证据段时的答题数（现为 82）。估计 1 GPU 小时以内（按项目记录的 30–50 分钟一次重训估）。
- 以前：ovo-124 量过基线；“难负例”方案在等用户确认；按句切分的目标在台账里没查到。

### 原则 2：需要多得多的配对数据（明确保留为候选答案）
- 文献支持的部分：读者冻结、由别的编码器写入的系统，配对数据最少也是 10^5 量级（C2C 50 万、xRAG 约 100 万、LLaVA 第一步 59.5 万、VideoStreaming 79 万），多的到 10^8–10^9（BLIP-2、Flamingo）或 10^9–10^11 token（ARC-Encoder、LCLM）。ICAE 和 xRAG 的消融都显示去掉大规模预训练会明显变差。SLAM-ASR 的能力在约 1.2 万步才出现，而我们的翻译器 1,000 步后验证损失就回升。
- 文献不支持的部分：投影层粗对齐用 10–20% 数据即饱和（2610.18598）；xRAG 在百万级数据后仍只带主题（2503.19114）。所以更多描述数据大概率能推迟过拟合、改善“是哪一段”，但不会单独带来“段内发生了什么”。
- 最便宜的检验：已在等确认的数据量检验（25% / 50% / 100% 描述数据，只训翻译器）就是它。按上面两条文献的预测：别的视频的句子对比会随数据改善，同视频别的时刻的句子对比基本不动。如果后者也随数据明显上升，就该去编码剩下的 17,407 段（项目记录估计约 5 GPU 小时）。
- 以前：ovo-122 已表明加问答题不是杠杆；描述数据量未测。

### 原则 3：索引和内容分开——让原生条目负责“找”，外来条目只提供内容
- 来源：海马索引理论（Teyler 与 DiScenna 1986；Goode 2020；Horner 2015）；键值记忆网络；Landmark Attention 的分组归一化；Cache-to-Cache 的残差融合；kNN-LM / Extended Mind（读者自己的键天然可寻址）。
- 对应：第 t 段外来条目的权重 = 读者此刻放在“来自第 t 段的原生条目”上的注意力之和；外来条目的值作为残差加到这些原生条目的输出上，或在段内再做一次小归一化。没有学出来的寻址，答题时不用第二个编码器，不存它的向量副本，仍是一个系统。它同时回避失败 3，因为外来条目不进共享归一化。
- 前提：(a) 读者对原生条目的注意力确实集中在证据段；(b) 证据段在有界记忆里还留有原生条目。
- 已有证据：ovo-32（问题的注意力定位证据条目 AUROC 0.731 [0.682, 0.765]，前后 4 秒 0.795；5 个视频 65 题；不是 2B 模型，也不是按段统计）。
- 最便宜的检验：对 LVBench 314 题，把答题时对原生条目的注意力按来源的 30 秒段求和，报告证据段排第一的比例（对照：随机 0.035，第二个编码器的相似度 0.358，读者对外来条目 0.017），以及证据段至少剩 1 个原生条目的题目比例。有现成注意力转储就是零 GPU，否则只前向约 0.2 GPU 小时。排第一的比例到 0.2 左右就值得搭。
- 局限：它不解决失败 1（位置给对时读者也只读出 122）。
- 以前：ms-08 做过“每块留 5% 原始键值 + 地标键”的两阶段读取（+0.030 [−0.005, +0.062]，未采用），对象是读者自己的块，不是外来条目；ovo-109 / ovo-119 是让读者直接找外来条目（失败）；ovo-113 里试过用第二个编码器的相似度寻址（已淘汰）。用原生注意力给外来条目定权在台账里没查到。

### 原则 4：外来内容要落在读者自己的编码子空间里；同源时用线性映射取逐层状态
- 来源：Sadtler 2014 与 Busch 2026（子空间内的新映射学得会，子空间外学不会）；模型拼接（2106.07682）；同家族键值岭回归（2608.03893）；KV-Lingo；BridgeKV；500xCompressor（键值好于输入层向量）。
- 对应：现在是“一个汇总向量 → 从头训练的翻译器 → 8 个输入层软 token → 读者自己算键值”。另一条路是在写入时取第二个编码器在汇总位置（或少数几个位置）的逐层键值，经按头的线性映射变成读者的键值，直接当条目存。仍是每段几个条目、流式一遍写完、不留副本。
- 前提：第二个编码器由读者的同一底座微调而来（项目记录，本次未核对），且微调没有把它的内部状态移得太远。这会改变“外来条目从哪里来”，属于设计层面的改动，需要用户决定。风险：任务说明第 4 点——读者自己的低频第二遍与原生条目并用是多余的；越接近原生编码，越可能重复。
- 最便宜的检验（两步）：① 零训练、可能零 GPU：现有外来条目的键和值，有多少方差落在原生条目键 / 值的前 k 个主成分张成的子空间里（按层、按头；对照：另一半原生条目）。比例很低就直接解释了失败 1 和 2。② 约 0.3 GPU 小时：500 个片段上同时跑两个模型，按层按头做岭回归，看留出集上第二个编码器的键值能解释读者键值多少方差（参照值：56% / 32%）。
- 以前：台账 ovo-100 以后的行里没有查到子空间、逐层状态或线性映射一类的实验。

### 原则 5：混合索引先把分数校准到可比，再去掉外来条目键里的公共方向
- 来源：联邦检索的结果合并（不同库分数不可比，先回归到统一尺度）；模态间隙的秩一方向（2609.36101）；并行编码下打分尺度和键范数异常（2412.16545）；吸盘 token 来自少数超大激活维度（2503.03321）。
- 对应：只在“找”的一侧动手——每个头给外来条目的打分减去一个常数使其均值与原生条目持平，并从外来条目的键里投影掉它们的公共方向；值不动。
- 最便宜的检验（零 GPU，用已存的键和查询）：按头比较外来与原生条目的键范数和平均打分；做上述两步后离线重算两样——外来条目的总注意力份额，以及证据段在外来条目内部排第一的比例（现为 0.017）。若投影后排第一的比例明显高于随机 0.035，说明内容在残差里、被公共方向盖住了；若仍在随机水平，说明键里根本没有内容，回到原则 1、4。
- 以前：ovo-113 里试过在值上减组均值（已淘汰）；输入侧去均值无效（公共方向由翻译器自己产生）；ovo-41 是 9B 上改读取归一化。键一侧按头校准在台账里没查到。

### 原则 6：用“读者读文字描述时的自己”当老师，监督信号由读者自己生成
- 来源：xRAG 的自蒸馏（微调时比普通损失重要）；PISCO（不预训练，只做蒸馏，45.3 万问题）；AzeroS（监督由冻结语言模型读“输入的文字版”生成，不带任务指令，只训投影层）；2602.15856 与 Progressive Cramming（完整重建目标带来吸注意力和“脆的操纵”）；感觉假体（目标是引出与自然输入相似的内部反应）。
- 对应：老师 = 读者读这一段的文字描述；学生 = 读者读 8 个外来条目；让读者自己就描述写若干自由续写或问句的回答，学生向老师的输出分布对齐。老师读的是文字不是原画面，所以不是用户否定过的那种做法；信号走的是读者写描述的同一条路径，不是选择题。1.16 万段描述各配几条，可得 10^4–10^5 对。
- 前提与上限：老师最多知道描述里写了的东西。读者只读证据段的文字描述能答对多少题还没量过（未检查），这是它的上限，应先量。
- 最便宜的检验：先量上限——LVBench 证据段若有文字描述，读者只读描述答题（约 0.2 GPU 小时）。上限明显高于 122 才值得做蒸馏试点（约 2 GPU 小时）。
- 以前：ovo-85 的老师读原画面（已否定）。读文字描述的老师在台账里没查到。

### 原则 7：写入时闭环——写完让读者读一遍，用第二个编码器检查，再修
- 来源：Vec2Text（一次生成 BLEU 31.9 → 迭代修正 97.3，完全一致 0% → 92%）；Cramming（对单个样本直接优化输入向量能装下远多于编码器一次给出的内容）；失配解码理论；Choi 2016。
- 对应：每段写完 8 个条目后，在写入时对这 8 个条目做几步优化，目标由第二个编码器在写入时给出（例如让读者对“第二个编码器认为最像这一段的描述句”的偏好高于“最像但属于别段的句子”）。答题时不用第二个编码器。
- 代价与风险：每 30 秒多几次读者的前向和反向；Progressive Cramming 提示逐样本优化出的向量可能是脆的。
- 最便宜的检验：取 100 个 LVBench 证据段，各优化 20 步，看只给证据段时的答题数相对 82 / 122 的变化（约 0.5 GPU 小时）。优先级最低。
- 以前：台账里没查到。

### 建议的先后
先做三个零 GPU 或近零 GPU 的测量，它们决定后面走哪条：原则 4 第 ① 步（外来条目是否落在原生子空间内）、原则 5（校准后键里有没有内容）、原则 3（原生注意力能否按段定位）。再做原则 1（按句切分目标）和原则 2（数据量）这两个一小时级的训练。原则 6、7 等上限量出来再定。

## 7. 来源表

读到的程度：F = 读了正文片段；A = 只读摘要；W = 网页检索到的摘要或片段。发表处取自 Semantic Scholar 记录。

| # | 标题 | 年 | 发表处 | 链接 | 程度 |
|---|---|---|---|---|---|
| 1 | xRAG: Extreme Context Compression for Retrieval-augmented Generation with One Token | 2024 | NeurIPS | [arXiv 2405.13792](https://arxiv.org/abs/2405.13792) | F |
| 2 | Understanding and Improving Information Preservation in Prompt Compression for LLMs | 2025 | EMNLP Findings | [arXiv 2503.19114](https://arxiv.org/abs/2503.19114) | F |
| 3 | In-context Autoencoder for Context Compression in a Large Language Model (ICAE) | 2023 | ICLR | [arXiv 2307.06945](https://arxiv.org/abs/2307.06945) | F |
| 4 | 500xCompressor: Generalized Prompt Compression for Large Language Models | 2024 | ACL | [arXiv 2408.03094](https://arxiv.org/abs/2408.03094) | F |
| 5 | Learning to Compress Prompts with Gist Tokens | 2023 | NeurIPS | [arXiv 2304.08467](https://arxiv.org/abs/2304.08467) | F |
| 6 | Adapting Language Models to Compress Contexts (AutoCompressors) | 2023 | EMNLP | [arXiv 2305.14788](https://arxiv.org/abs/2305.14788) | F |
| 7 | Compressed Context Memory For Online Language Model Interaction (CCM) | 2023 | ICLR | [arXiv 2312.03414](https://arxiv.org/abs/2312.03414) | F |
| 8 | A Silver Bullet or a Compromise for Full Attention? A Comprehensive Study of Gist Token-based Context Compression | 2024 | ACL | [arXiv 2412.17483](https://arxiv.org/abs/2412.17483) | F |
| 9 | ARC-Encoder: learning compressed text representations for large language models | 2025 | TMLR | [arXiv 2510.20535](https://arxiv.org/abs/2510.20535) | F |
| 10 | End-to-End Context Compression at Scale (LCLM) | 2026 | arXiv | [arXiv 2606.09659](https://arxiv.org/abs/2606.09659) | F |
| 11 | PISCO: Pretty Simple Compression for Retrieval-Augmented Generation | 2025 | ACL | [arXiv 2501.16075](https://arxiv.org/abs/2501.16075) | F |
| 12 | Context Embeddings for Efficient Answer Generation in RAG (COCOM) | 2024 | arXiv | [arXiv 2407.09252](https://arxiv.org/abs/2407.09252) | A |
| 13 | Rethinking Soft Compression in Retrieval-Augmented Generation: A Query-Conditioned Selector Perspective | 2026 | WWW | [arXiv 2602.15856](https://arxiv.org/abs/2602.15856) | F |
| 14 | Data Distribution Matters: A Data-Centric Perspective on Context Compression for Large Language Model | 2026 | arXiv | [arXiv 2602.01778](https://arxiv.org/abs/2602.01778) | A |
| 15 | Cramming 1568 Tokens into a Single Vector and Back Again | 2025 | ACL | [arXiv 2502.13063](https://arxiv.org/abs/2502.13063) | A |
| 16 | Progressive Cramming: Reliable Token Compression and What It Reveals | 2026 | arXiv | [arXiv 2607.21231](https://arxiv.org/abs/2607.21231) | F |
| 17 | Text Embeddings Reveal (Almost) As Much As Text (Vec2Text) | 2023 | EMNLP | [arXiv 2310.06816](https://arxiv.org/abs/2310.06816) | F |
| 18 | Vector-ICL: In-context Learning with Continuous Vector Representations | 2024 | ICLR | [arXiv 2410.05629](https://arxiv.org/abs/2410.05629) | F |
| 19 | BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models | 2023 | ICML | [arXiv 2301.12597](https://arxiv.org/abs/2301.12597) | F |
| 20 | Flamingo: a Visual Language Model for Few-Shot Learning | 2022 | NeurIPS | [arXiv 2204.14198](https://arxiv.org/abs/2204.14198) | F |
| 21 | Visual Instruction Tuning (LLaVA) | 2023 | NeurIPS | [arXiv 2304.08485](https://arxiv.org/abs/2304.08485) | F |
| 22 | Rethinking Projector Training in Multimodal LLMs | 2026 | arXiv | [arXiv 2610.18598](https://arxiv.org/abs/2610.18598) | F |
| 23 | Lost in Space: Probing Fine-grained Spatial Understanding in Vision and Language Resamplers | 2024 | NAACL | [arXiv 2404.13594](https://arxiv.org/abs/2404.13594) | A |
| 24 | Implicit Multimodal Alignment: On the Generalization of Frozen LLMs to Multimodal Inputs | 2024 | arXiv | [arXiv 2405.16700](https://arxiv.org/abs/2405.16700) | A |
| 25 | Ovis: Structural Embedding Alignment for Multimodal Large Language Model | 2024 | arXiv | [arXiv 2405.20797](https://arxiv.org/abs/2405.20797) | F |
| 26 | LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention | 2023 | arXiv | [arXiv 2303.16199](https://arxiv.org/abs/2303.16199) | F |
| 27 | An Embarrassingly Simple Approach for LLM with Strong ASR Capacity (SLAM-ASR) | 2024 | arXiv | [arXiv 2402.08846](https://arxiv.org/abs/2402.08846) | F |
| 28 | AzeroS: Extending LLM to Speech with Self-Generated Instruction-Free Tuning | 2025 | arXiv | [arXiv 2601.06086](https://arxiv.org/abs/2601.06086) | A |
| 29 | Alignment Is All You Need: Instruction-Free Training for General Audio-Language Models | 2026 | arXiv | [arXiv 2608.18132](https://arxiv.org/abs/2608.18132) | A |
| 30 | Generalization through Memorization: Nearest Neighbor Language Models (kNN-LM) | 2019 | ICLR | [arXiv 1911.00172](https://arxiv.org/abs/1911.00172) | F |
| 31 | Memorizing Transformers | 2022 | ICLR | [arXiv 2203.08913](https://arxiv.org/abs/2203.08913) | F |
| 32 | Extended Mind Transformers | 2024 | arXiv | [arXiv 2406.02332](https://arxiv.org/abs/2406.02332) | F |
| 33 | Unlimiformer: Long-Range Transformers with Unlimited Length Input | 2023 | NeurIPS | [arXiv 2305.01625](https://arxiv.org/abs/2305.01625) | A |
| 34 | Augmenting Language Models with Long-Term Memory (LongMem) | 2023 | NeurIPS | [arXiv 2306.07174](https://arxiv.org/abs/2306.07174) | F |
| 35 | Improving language models by retrieving from trillions of tokens (RETRO) | 2021 | ICML | [arXiv 2112.04426](https://arxiv.org/abs/2112.04426) | A |
| 36 | Long-Context Language Modeling with Parallel Context Encoding (CEPE) | 2024 | ACL | [arXiv 2402.16617](https://arxiv.org/abs/2402.16617) | F |
| 37 | Landmark Attention: Random-Access Infinite Context Length for Transformers | 2023 | NeurIPS | [arXiv 2305.16300](https://arxiv.org/abs/2305.16300) | F |
| 38 | Focused Transformer: Contrastive Training for Context Scaling | 2023 | NeurIPS | [arXiv 2307.03170](https://arxiv.org/abs/2307.03170) | F |
| 39 | Retrieval Head Mechanistically Explains Long-Context Factuality | 2024 | ICLR | [arXiv 2404.15574](https://arxiv.org/abs/2404.15574) | F |
| 40 | A Broader Look into MLLM's Retrieval Heads | 2026 | arXiv | [arXiv 2610.32411](https://arxiv.org/abs/2610.32411) | A |
| 41 | Key-Value Memory Networks for Directly Reading Documents | 2016 | EMNLP | [arXiv 1606.03126](https://arxiv.org/abs/1606.03126) | A |
| 42 | Distilling Knowledge from Reader to Retriever for Question Answering | 2020 | ICLR | [arXiv 2012.04584](https://arxiv.org/abs/2012.04584) | A |
| 43 | Promptagator: Few-shot Dense Retrieval From 8 Examples | 2022 | ICLR | [arXiv 2209.11755](https://arxiv.org/abs/2209.11755) | A |
| 44 | On the Theoretical Limitations of Embedding-Based Retrieval | 2025 | ICLR | [arXiv 2508.21038](https://arxiv.org/abs/2508.21038) | A |
| 45 | Towards Backward-Compatible Representation Learning | 2020 | CVPR | [arXiv 2003.11942](https://arxiv.org/abs/2003.11942) | A |
| 46 | Towards Cross-modal Backward-compatible Representation Learning for Vision-Language Models | 2024 | ICCV（S2 记录） | [arXiv 2405.14715](https://arxiv.org/abs/2405.14715) | A |
| 47 | One Geometry, Different Outcomes: Readout-Dependent Effects of the Modality Gap in Vision-Language Models | 2026 | arXiv | [arXiv 2609.36101](https://arxiv.org/abs/2609.36101) | A |
| 48 | A Semisupervised Learning Method to Merge Search Engine Results (Si & Callan) | 2003 | ACM TOIS | [cs.cmu.edu](https://www.cs.cmu.edu/~callan/Papers/tois03-lsi.pdf) | W |
| 49 | Robust Result Merging Using Sample-Based Score Estimates (Shokouhi & Zobel) | 2009 | ACM TOIS | [unimelb](https://people.eng.unimelb.edu.au/jzobel/fulltext/acmtois09.pdf) | W |
| 50 | When Do Prompting and Prefix-Tuning Work? A Theory of Capabilities and Limitations | 2023 | ICLR 2024 | [arXiv 2310.19698](https://arxiv.org/abs/2310.19698) | A |
| 51 | PrefixMemory-Tuning: Modernizing Prefix-Tuning by Decoupling the Prefix from Attention | 2025 | ICLR（S2 记录） | [arXiv 2506.13674](https://arxiv.org/abs/2506.13674) | F |
| 52 | Attention Entropy is a Key Factor: An Analysis of Parallel Context Encoding with Full-attention-based Pre-trained Language Models | 2024 | ACL | [arXiv 2412.16545](https://arxiv.org/abs/2412.16545) | F |
| 53 | See What You Are Told: Visual Attention Sink in Large Multimodal Models | 2025 | ICLR | [arXiv 2503.03321](https://arxiv.org/abs/2503.03321) | A |
| 54 | When Sinks Help or Hurt: Unified Framework for Attention Sink in Large Vision-Language Models | 2026 | ECCV（S2 记录） | [arXiv 2604.03316](https://arxiv.org/abs/2604.03316) | A |
| 55 | When Language Overrules: Revealing Text Dominance in Multimodal Large Language Models | 2025 | arXiv | [arXiv 2508.10552](https://arxiv.org/abs/2508.10552) | A |
| 56 | Vision Transformers Need Registers | 2023 | ICLR | [arXiv 2309.16588](https://arxiv.org/abs/2309.16588) | A |
| 57 | Cache-to-Cache: Direct Semantic Communication Between Large Language Models | 2025 | ICLR 2026 | [arXiv 2510.03215](https://arxiv.org/abs/2510.03215) | F |
| 58 | Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse | 2026 | arXiv | [arXiv 2608.03893](https://arxiv.org/abs/2608.03893) | F |
| 59 | KV-Lingo: Learning KV-Cache Translators with Distillation | 2026 | arXiv | [arXiv 2609.32610](https://arxiv.org/abs/2609.32610) | A |
| 60 | BridgeKV: Large-Model Prefill and Small-Model Decoding for LLM Inference via KV Cache Translation | 2026 | arXiv | [arXiv 2611.11761](https://arxiv.org/abs/2611.11761) | A |
| 61 | Revisiting Model Stitching to Compare Neural Representations | 2021 | NeurIPS | [arXiv 2106.07682](https://arxiv.org/abs/2106.07682) | A |
| 62 | Streaming Long Video Understanding with Large Language Models (VideoStreaming) | 2024 | NeurIPS | [arXiv 2405.16009](https://arxiv.org/abs/2405.16009) | F |
| 63 | Flash-VStream: Memory-Based Real-Time Understanding for Long Video Streams | 2024 | arXiv | [arXiv 2406.08085](https://arxiv.org/abs/2406.08085) | F |
| 64 | MA-LMM: Memory-Augmented Large Multimodal Model for Long-Term Video Understanding | 2024 | CVPR | [arXiv 2404.05726](https://arxiv.org/abs/2404.05726) | F |
| 65 | Video-XL: Extra-Long Vision Language Model for Hour-Scale Video Understanding | 2024 | CVPR | [arXiv 2409.14485](https://arxiv.org/abs/2409.14485) | F |
| 66 | Streaming Video Question-Answering with In-context Video KV-Cache Retrieval (ReKV) | 2025 | ICLR | [arXiv 2503.00540](https://arxiv.org/abs/2503.00540) | A |
| 67 | StreamMem: Query-Agnostic KV Cache Memory for Streaming Video Understanding | 2025 | arXiv | [arXiv 2508.15717](https://arxiv.org/abs/2508.15717) | A |
| 68 | The hippocampal memory indexing theory (Teyler & DiScenna) | 1986 | Behavioral Neuroscience | [doi:10.1037//0735-7044.100.2.147](https://doi.org/10.1037//0735-7044.100.2.147) | W |
| 69 | The hippocampal indexing theory and episodic memory: Updating the index (Teyler & Rudy) | 2007 | Hippocampus | [doi:10.1002/hipo.20350](https://doi.org/10.1002/hipo.20350) | W |
| 70 | An Integrated Index: Engrams, Place cells, and Hippocampal Memory | 2020 | Neuron | [doi:10.1016/j.neuron.2020.07.011](https://doi.org/10.1016/j.neuron.2020.07.011) | A |
| 71 | Evidence for holistic episodic recollection via hippocampal pattern completion | 2015 | Nature Communications | [doi:10.1038/ncomms8462](https://doi.org/10.1038/ncomms8462) | A |
| 72 | Neural constraints on learning (Sadtler et al.) | 2014 | Nature | [doi:10.1038/nature13665](https://doi.org/10.1038/nature13665) | A |
| 73 | Human learning of noninvasive brain–computer interfaces via manifold geometry | 2026 | Nature Neuroscience | [doi:10.1038/s41593-026-02311-2](https://doi.org/10.1038/s41593-026-02311-2) | A |
| 74 | Eliciting naturalistic cortical responses with a sensory prosthesis via optimized microstimulation | 2016 | Journal of Neural Engineering | [doi:10.1088/1741-2560/13/5/056007](https://doi.org/10.1088/1741-2560/13/5/056007) | A |
| 75 | Biomimetic sensory feedback through peripheral nerve stimulation improves dexterous use of a bionic hand | 2019 | Science Robotics | [doi:10.1126/scirobotics.aax2352](https://doi.org/10.1126/scirobotics.aax2352) | A |
| 76 | Information-Theoretic Foundations of Mismatched Decoding | 2020 | Foundations and Trends in Communications and Information Theory | [arXiv 2003.11694](https://arxiv.org/abs/2003.11694) | A |
| 77 | Pre-Decoder Processing Functions for a DMC with Mismatched Decoding | 2024 | ISIT | [arXiv 2406.17476](https://arxiv.org/abs/2406.17476) | A |

## 8. 未检查项与局限

- 三个零 GPU 测量（原则 3、4 第 ① 步、5）本次没有跑：需要先确认 2B 模型在 LVBench 上有没有存下答题时的键、查询或注意力，这一点没有查。
- 读者只读证据段文字描述能答对多少题（原则 6 的上限）没有量。
- 第二个编码器与读者同源这一点取自项目记录，没有去核对模型卡或权重。
- 表里“读者是否冻结”一栏按论文自己的描述填，没有看代码。
- 没有查到的方向：压缩条目与未压缩原生条目并存时仍有增益的专门研究；第二个编码器写摘要而大语言模型全程冻结的长视频系统。没查到不等于不存在。
- 本目录文件：`cross_domain.md`、`probe_desc_sentences.py/.out`、`probe_desc_clips.py/.out`。
