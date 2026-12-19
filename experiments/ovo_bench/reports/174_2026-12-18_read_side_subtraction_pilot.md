# ovo-174: two-pass read on 9B. Does removing the template-token part of the question's attention help by itself? (pilot, 20 LVBench videos)

2026-12-18 / 19, Yue with Claude. Pilot started from the user's request of 2026-12-18 after reading PR #14 (read-side "Q-Denoise"); no ticket or issue. Not part of the paper's method: the stream and what is stored are unchanged.

## Setup
Qwen3.5-9B, M 8,192, LVBench subset data/qsel51.json (20 videos, 314 q), one Later-Use stream per video (m161 base), every read on the same cache in the same job, 4 cyclic option orders. Script m174.py (md5 e23fe479; m161.py + a read-only probe and bias reads; formulas of PR #14 `bayes_kl_gated` at 0ee55de re-written, not imported), review reviews/174_review.md (READY AFTER FIXES, fixes applied before the smoke), analysis an174.py -> results/r174/an174.out. Jobs: smoke 37207730, pilot 37207841 (array 0-3); 1.65 GPU-h. All checks pass in the smoke and in the first video of each part. Judge layers 11 and 15; compression scale 1.0 on every video.

Reads: plain = ordinary read. raw = second read with an attention bias on the stored entries, built from the question's attention at layers 11/15 (per-second timeline, log-prior bias). sub = the same after projecting out, per KV head, the attention of the instruction/chat-template tokens (the idea under test). other = the sub bias of another question of the same video (half-way round its list). sub_ts = sub + PR #14's timestamp regex (PR #14 as shipped; reads the question text by rule).

## Accuracy (314 q, %)
| read | original order | mean of 4 orders | order-averaged scores | first option % (orig) |
|---|---|---|---|---|
| plain | 62.7 | 62.3 | 65.6 | 18.5 |
| raw | 63.7 | 63.4 | 66.6 | 18.8 |
| sub | 63.1 | 63.5 | 66.6 | 19.4 |
| sub_ts | 63.7 | 63.8 | 67.5 | 19.4 |
| other | 60.5 | 59.8 | 61.1 | 19.1 |

| difference | original order [95% CI] | flips + / - | mean of 4 orders [95% CI] | order-averaged [95% CI] |
|---|---|---|---|---|
| raw - plain | +1.0 [-2.5, +4.4] | 17 / 14 | +1.0 [-0.6, +2.5] | +1.0 [-0.9, +2.9] |
| sub - plain | +0.3 [-3.0, +3.8] | 15 / 14 | +1.1 [-0.5, +2.5] | +1.0 [-0.7, +2.9] |
| sub - raw | -0.6 [-1.9, +0.6] | 2 / 4 | +0.1 [-0.5, +0.6] | +0.0 [+0.0, +0.0] |
| sub - other | +2.5 [-0.6, +5.8] | 20 / 12 | +3.7 [+1.7, +5.6] | +5.4 [+2.3, +8.7] |
| other - plain | -2.2 [-5.1, +0.3] | 6 / 13 | -2.5 [-4.2, -0.8] | -4.5 [-7.6, -1.6] |
| sub_ts - sub | +0.6 [+0.0, +1.6] | 2 / 0 | +0.3 [+0.0, +0.7] | +1.0 [+0.0, +2.0] |
| sub_ts - plain | +1.0 [-2.6, +4.5] | 17 / 14 | +1.4 [-0.2, +2.9] | +1.9 [-0.3, +4.1] |

sub - other where the control question's evidence is more than 60 s away (266 of 314 questions): original order +2.3 [-1.5, +6.2], mean of 4 orders +3.7 [+1.5, +5.7]

## Evidence diagnostic (offline, uses LVBench evidence spans)
Evidence diagnostic (offline). Questions with a span <= 120 s: 279; left out: {'no_span': 0, 'long_span': 35, 'outside': 0}; of the 279, 4 have no stored entry in their evidence seconds in any judge layer (in the timeline row only)
| measure | raw median | sub median | raw share > 1 | sub share > 1 | log2(sub / raw), mean over videos [95% CI] | n |
|---|---|---|---|---|---|---|
| smoothed timeline | 6.68 | 6.88 | 0.910 | 0.907 | +0.022 [-0.019, +0.066] | 279 |
| layer 11 (stored entries) | 5.12 | 5.43 | 0.887 | 0.869 | -0.108 [-0.250, +0.010] | 275 |
| layer 15 (stored entries) | 6.54 | 6.44 | 0.875 | 0.861 | -0.123 [-0.222, -0.036] | 273 |
evidence inside the top 5% of seconds of the smoothed timeline: raw 0.839, sub 0.835 (rough chance 0.442)
projection coefficient (mean over questions and KV heads) per judge layer: {'11': 8.47, '15': 6.92} | mean gate g per read: {'raw': 0.552, 'sub': 0.562, 'other': 0.562, 'sub_ts': 0.716} | mean lowest / highest bias per read (logits): {'raw': [-1.51, 1.62], 'sub': [-1.61, 1.63], 'other': [-1.61, 1.63], 'sub_ts': [-2.03, 2.14]}
Correlation between two questions of the same video (attention per stored entry per second):
| judge layer | template part | raw | after subtraction |
|---|---|---|---|
| 11 | 0.459 | 0.282 | 0.184 |
| 15 | 0.500 | 0.243 | 0.199 |

## Time written in the question stem (48 of 314)
| group | n | plain | sub | sub_ts | sub_ts - sub (mean of 4 orders) [95% CI] | sub - plain (mean of 4 orders) [95% CI] |
|---|---|---|---|---|---|---|
| time in the stem | 48 | 55.2 | 58.3 | 60.4 | +2.1 [+0.0, +5.7] | +3.1 [-1.1, +11.3] |
| no time in the stem | 266 | 63.6 | 64.4 | 64.4 | +0.0 [+0.0, +0.0] | +0.8 [-1.3, +2.5] |

## Verdict
- The subtraction by itself: no effect (rule R1 false). The raw attention at layers 11 / 15 already sits on the evidence seconds (median 5.12 / 6.54 times the stored entries' share); after the subtraction 5.43 / 6.44, and the paired ratio is not above 0 in either layer. Accuracy sub - raw: +0.1 [-0.5, +0.6] (mean of 4 orders), flips 2 / 4. The template part is not the same for every question (correlation 0.46 to 0.50), so it is not a clean "question-independent" component.
- The two-pass read itself: positive point estimate, not measurable at 314 q (raw - plain +1.0 [-0.6, +2.5], sub - plain +1.1 [-0.5, +2.5], mean of 4 orders). The bias is question-specific: another question's bias is worse than no bias (-2.5 [-4.2, -0.8]) and sub - other is +3.7 [+1.7, +5.6].
- The timestamp rule adds +2.1 [+0.0, +5.7] on the 48 questions with a time in the stem and nothing elsewhere (by construction).
Rules: R1 subtraction sharpens (layer 15: sub median >= 1.5 and log2 ratio CI above 0): False; R2 propose the full set (R1, sub - plain >= +1.0, sub - other > 0): False

## Limits
Pilot: 20 videos; 314 questions cannot detect a 2 to 3 point effect. One model and one benchmark. No baseline memory (Random, DeltaS) under the same read, so whether a gain is specific to Later-Use Memory is untested. The evidence diagnostic uses annotations (offline). The contrast with ovo-170 (2B, full cache, layer 3 head 0: 1.20) differs in model, layer, memory and token aggregation.
