# ovo-175: two-pass read on the stored memory, Qwen3.5-9B, LVBench full set

2026-12-19/20, Yue (with Claude). No training. Follows the ovo-174 pilot (20 videos), whose own rule did not propose the full set
(the template subtraction does not sharpen the attention); the user chose to run the full set to test the two-pass read itself.

## Setup
Qwen3.5-9B, LVBench 103 videos / 1,549 q, one Later-Use stream per video (m161 base), M = 8,192. Reads on the same cache in one job
(script m174.py, md5 e23fe479): plain; second read with a soft bias on stored columns from the question's own attention at layers 11 / 15
(raw); the same after projecting out the template-token part (sub); sub + PR #14 timestamp rule (sub_ts); sub bias of the question half-way
round the same video's list (other, control). Analysis an174.py, output results/r175/an175.out.
Jobs: 37265452 (array 0-15; 15 parts COMPLETED; part 1 exit 3 on its first video: "-inf bias vs entries removed" max logit diff 0.875 > 0.5,
same answer 18/18, all other checks pass) and 37309143 (part 1 rerun with m175.py = m174.py with that one threshold 1.0, user 2026-12-20;
the rerun's value was 0.375, so it also passes 0.5). 16/16 first-video checks pass. 14.05 GPU-h (per-video totals).

## Main table (copied from an175.out)
| read | original order | mean of 4 orders | order-averaged scores | first option % |
|---|---|---|---|---|
| plain | 55.8 | 56.8 | 59.4 | 19.2 |
| raw | 57.8 | 58.3 | 59.7 | 19.1 |
| sub | 58.4 | 58.5 | 59.9 | 19.0 |
| sub_ts | 58.7 | 59.0 | 60.7 | 19.1 |
| other | 54.6 | 55.6 | 57.5 | 18.0 |

| difference | original order [95% CI] | flips + / - | mean of 4 orders [95% CI] | order-averaged [95% CI] |
|---|---|---|---|---|
| raw - plain | +2.0 [+0.7, +3.3] | 65 / 34 | +1.6 [+0.9, +2.2] | +0.3 [-0.8, +1.5] |
| sub - plain | +2.6 [+1.2, +4.0] | 72 / 32 | +1.7 [+1.0, +2.4] | +0.5 [-0.7, +1.7] |
| sub - raw | +0.6 [+0.1, +1.2] | 16 / 7 | +0.1 [-0.2, +0.5] | +0.2 [-0.3, +0.7] |
| sub - other | +3.8 [+2.3, +5.3] | 103 / 44 | +2.8 [+1.9, +3.7] | +2.4 [+0.9, +3.9] |
| other - plain | -1.2 [-2.5, +0.1] | 41 / 60 | -1.1 [-2.0, -0.3] | -1.9 [-3.1, -0.6] |
| sub_ts - sub | +0.3 [-0.1, +0.8] | 8 / 3 | +0.6 [+0.3, +0.9] | +0.8 [+0.4, +1.4] |

95% CI: video-level bootstrap, 10,000 draws. Time written in the stem (206 q): sub_ts - sub +4.4 [+2.4, +6.5] (mean of 4 orders);
other 1,343 q: +0.0. Control pairs with evidence > 60 s apart (1,270 q): sub - other +3.2 [+2.1, +4.2] (mean of 4 orders).
Lead check from the per-question files (original order, right of 1,549): plain 865, raw 896, sub 905, other 846.

Evidence diagnostic (offline, 1,235 q with a span <= 120 s): enrichment of the attention on the evidence seconds, median raw / sub:
layer 11 4.03 / 4.05, layer 15 5.10 / 4.99, smoothed timeline 5.15 / 5.25; log2(sub / raw) layer 15 -0.157 [-0.219, -0.104].
Rules R1 / R2 of the pilot: False / False.

## Controls
Another question's bias of the same video lowers accuracy (-1.1 mean of 4 orders), so the gain is specific to the question. The read on a
Random store (any baseline could copy the read) is ovo-177, not part of this run.

## Verdict
The two-pass read with the question's own attention adds +1.6 [+0.9, +2.2] (mean of 4 orders; +2.0 in the original order) on the full
set; the template subtraction adds nothing over the raw attention; the timestamp rule helps only questions with a time in the stem.
Kept as a candidate read, pending the Random-store control (ovo-177).

## Limits
One benchmark. With order-averaged scores (analysis only) the gain is +0.3 [-0.8, +1.5]; part of the gain depends on option position, not on
first-option preference (first option % unchanged). Biased reads are not bitwise reproducible between runs (float32 scatter_add_ in the
per-second timeline; <= 0.25 logits, no answer changed in the ovo-177 smoke); comparisons here are inside one job. Part 1 ran with m175.py.
