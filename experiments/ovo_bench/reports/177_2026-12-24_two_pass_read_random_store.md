# ovo-177: does the two-pass read help any store? The same read on a Random store, Qwen3.5-9B, LVBench full set

2026-12-20/24, Yue (with Claude). No training. Control for ovo-175 (the two-pass read of PR 14 on the Later-Use store).

## Setup
Qwen3.5-9B, LVBench 103 videos / 1,549 q, M = 8,192. Script m177.py --ret rand (md5 57748fdf) = m174.py with the Later-Use score replaced by a random score
(Random store of ovo-150/161: same layers, budget and recent window; same number of stored entries per layer and same CR scale on every
video). Reads as in ovo-175: plain; raw (second read biased by the question's own attention at layers 11 / 15); sub (template part projected out);
sub_ts (sub + timestamp rule = PR 14 as shipped); other (another question's bias, control). Paired by question with ovo-175 (two separate runs).
Analysis an177.py (output results/r177/an177.out; Random store alone: an174_rand.out). Review: reviews/177_review.md.
Jobs: 37314104 (array 0-15, all COMPLETED, 16/16 first-video checks pass); smokes 37309144 (failed: asked for bitwise equal biased reads, which
float32 scatter_add_ does not give) and 37314103 (passed). 12.17 GPU-h (per-video totals of the full run).

## Main table (copied from an177.out)
| read | ours, original | ours, mean of 4 orders | random, original | random, mean of 4 orders |
|---|---|---|---|---|
| plain | 55.8 | 56.8 | 49.0 | 49.9 |
| raw | 57.8 | 58.3 | 50.7 | 51.6 |
| sub | 58.4 | 58.5 | 50.6 | 51.6 |
| sub_ts | 58.7 | 59.0 | 51.1 | 52.0 |
| other | 54.6 | 55.6 | 49.1 | 49.5 |

| read - plain | gain on ours, mean of 4 | gain on random, mean of 4 | flips + / - on random (orig.) | gain(ours) - gain(random), original | the same, mean of 4 |
|---|---|---|---|---|---|
| raw | +1.6 [+0.9, +2.2] | +1.6 [+1.1, +2.2] | 50 / 23 | +0.3 [-1.4, +1.9] | -0.1 [-1.0, +0.8] |
| sub | +1.7 [+1.0, +2.4] | +1.7 [+1.1, +2.4] | 53 / 28 | +1.0 [-0.9, +2.8] | -0.0 [-1.1, +1.0] |
| sub_ts | +2.3 [+1.4, +3.1] | +2.1 [+1.4, +2.9] | 61 / 29 | +0.8 [-1.0, +2.7] | +0.1 [-1.0, +1.3] |
| other | -1.1 [-2.0, -0.3] | -0.4 [-0.9, +0.1] | 28 / 26 | -1.4 [-3.0, +0.2] | -0.7 [-1.7, +0.2] |

Lead of our store with the plain read: +6.8 [+4.6, +9.1] original, +6.9 [+5.4, +8.3] mean of 4 orders.
95% CI: video-level bootstrap, 10,000 draws. Lead check from the per-question files (Random store, original order, right of 1,549): plain 759,
raw 786, sub 784, sub_ts 791, other 761.

## Rules (written before the run) and verdict
G1, the read helps the Random store (raw - plain, mean of 4 orders, CI above 0): **True**. G2, the gain is larger on our store: **False**.
Verdict by the rule: **a generic read that any baseline can copy, not a contribution of Later-Use Memory**. It moves both stores up by the
same amount and leaves the lead of our store unchanged.

## Limits
One benchmark, one model. The two stores come from separate runs, so a gain difference below about 1 point is not measurable. With
order-averaged scores (analysis only) the gain is +1.4 [+0.5, +2.3] on Random and +0.3 [-0.8, +1.5] on ours (ovo-175).
