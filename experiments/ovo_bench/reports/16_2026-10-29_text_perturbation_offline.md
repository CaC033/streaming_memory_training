# ovo-16 文字扰动的离线估计（零 GPU，基于 ovo-12 逐题结果，2026-10-29）

状态：诊断分析（不是新实验；只用 ovo-12 已有的 logit）。

## 问题
ovo-12 里加任何 2K 记录都会改变约 24% 的答案（本视频 24.1%、别的视频 24.0%）。用户要求先离线估计三类办法：按需读、抵消共同偏移、改记录。

## 方法
- 数据：results/lvb_rec12，完整 LVBench 1,549 题；读法 main、rec_multi_m（同预算）、rec_multi（+2K）、rec_multi_other(_m)（别的视频记录）。
- 每种办法的参数在一半视频上选、在另一半上评（二折，按视频分），重复 5 种随机分法；CI 为视频 bootstrap（第一种分法）。
- 按需读：(a) 用题型标签（上限，不可用于方法）；(b) 只看问题文字的关键词规则；(c) 视觉答案最大概率低于阈值才读；(d) 两种答案取更有把握的一个。
- 抵消共同偏移：log p(细节库 A) + λ·(log p(本视频记录) − log p(别的视频记录))，以及以本视频记录为底的版本。
- 改记录（更短、挑选）需要新的前向，离线无法估计。

## 结果（相对只看细节库 A；全部题 [CI] | 聚合类 | 细节类）
```
text rule: reads on 487/1549 questions; precision for aggregation types 0.64, recall 0.48

######## record read same budget (own = rec_multi_m, null = rec_multi_other_m)
method                                     minus visual-only: all [CI] | aggregation | detail ; mean over 5 splits ; changed answers own / with other-video record as input
always                                      +0.9 [-1.1,+3.0] |  +4.3 |  -1.6 ;  +0.9 ; changed 24.1%
type labels (oracle)                        +1.8 [+0.6,+3.0] |  +4.3 |  +0.0 ;  +1.8 ; changed 11.1%
text rule                                   +0.5 [-0.6,+1.6] |  +2.3 |  -0.8 ;  +0.5 ; changed 8.5%
low visual confidence                       +1.1 [-0.7,+2.9] |  +4.0 |  -1.0 ;  +0.6 ; changed 18.1%
pick more confident                         +1.5 [-0.2,+3.3] |  +4.8 |  -0.8 ;  +1.4 ; changed 19.4%
cancel common shift: main + l(own-other)    +0.4 [-1.4,+2.2] |  +3.4 |  -1.8 ;  -0.1 ; changed 16.9%
cancel common shift: own + l(main-other)    +0.3 [-1.7,+2.2] |  +2.9 |  -1.7 ;  -0.1 ; changed 22.5%
text rule + cancel shift                    +0.5 [-0.2,+1.2] |  +1.1 |  +0.1 ;  +0.5 ; changed 2.8%
text rule or low confidence                 -0.1 [-1.6,+1.4] |  +2.8 |  -2.2 ;  +0.2 ; changed 15.6%

######## record read +2K (own = rec_multi, null = rec_multi_other)
method                                     minus visual-only: all [CI] | aggregation | detail ; mean over 5 splits ; changed answers own / with other-video record as input
always                                      +2.1 [+0.3,+4.1] |  +5.0 |  +0.0 ;  +2.1 ; changed 23.4%
type labels (oracle)                        +2.1 [+0.6,+3.5] |  +5.0 |  +0.0 ;  +2.1 ; changed 11.4%
text rule                                   +0.8 [-0.3,+2.1] |  +2.8 |  -0.6 ;  +0.8 ; changed 8.8%
low visual confidence                       +2.0 [+0.2,+4.0] |  +5.0 |  -0.1 ;  +1.8 ; changed 21.2%
pick more confident                         +2.0 [+0.4,+3.8] |  +5.0 |  -0.1 ;  +2.0 ; changed 19.2%
cancel common shift: main + l(own-other)    +1.5 [-0.4,+3.8] |  +4.8 |  -0.8 ;  +0.8 ; changed 21.1%
cancel common shift: own + l(main-other)    +2.1 [+0.3,+4.1] |  +5.0 |  +0.0 ;  +1.4 ; changed 23.4%
text rule + cancel shift                    +0.3 [-0.5,+1.1] |  +0.9 |  -0.2 ;  +0.3 ; changed 4.5%
text rule or low confidence                 +0.6 [-0.8,+2.2] |  +3.3 |  -1.2 ;  +1.4 ; changed 15.6%

placebo: same gating, reading the OTHER video record (same budget)
  text rule                     -0.5 [-1.4,+0.4] | agg  +0.2
  low visual confidence         -0.5 [-1.0,+0.1] | agg  -0.5
  pick more confident           -0.5 [-1.4,+0.5] | agg  +0.6
```

## 结论
1. 抵消共同偏移无效（同预算 +0.4 / +0.3，5 种分法平均 −0.1），与 ms-56 在旧设置下的结果一致。
2. 取更有把握的答案在同预算下最好：+1.5 [−0.2, +3.3]（5 种分法平均 +1.4），聚合类 +4.8、细节类 −0.8；同样的规则读别的视频记录为 −0.5，说明增益与内容有关。
3. 题型标签分流（上限）同预算 +1.8 [+0.6, +3.0]；只看问题文字的关键词规则太弱（精确率 0.64、召回率 0.48），只有 +0.5。
4. 新发现：+2K 版本（不删视觉条目）细节类为 +0.0，同预算版本细节类 −1.6。也就是说，同预算下细节题的损失主要来自删掉的约 2K 个视觉条目，而不是文字扰动本身；+2K 时扰动在细节题上正负抵消。+2K 总分 +2.1 [+0.3, +4.1]，各种分流都没有再提高。
5. 公平性提醒：+2K 版本读入 10,240 token，要和"细节库 A 多给 2K 视觉条目"比较才公平，这个对照还没有跑。

