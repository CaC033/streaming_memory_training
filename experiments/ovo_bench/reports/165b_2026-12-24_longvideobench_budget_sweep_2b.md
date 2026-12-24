# ovo-165b: does the lead over Random grow when the budget shrinks? LongVideoBench 15-60 min, Qwen3.5-2B

Run 2026-12-08, report written 2026-12-24, Yue (with Claude). No training. Issue #10. For the appendix (AGENTS section 8).

## Setup
LongVideoBench validation, 15-60 min group only: 564 questions / 188 videos; otherwise as ovo-165. Later-Use Memory and Random at M = 4,096 and 2,048 in one job per
video; the 8,192 rows come from the ovo-165 job. The recent window stays at 1,024, so the store per layer (3 / 7 / 11) holds 14,388 / 6,196 / 2,100 entries at
M = 8,192 / 4,096 / 2,048. Script `m165.py` (md5 9e6c744b; streams base4k / Brand4k / base2k / Brand2k).
Jobs: 36404065 (16 parts, all COMPLETED). First-video check of every part: the 4,096 stream equals the reference stream at the same schedule bitwise, 16/16. No out-of-memory.
Analysis `an_main_rows.py 165b`, output `results/r165/an165b.out`.

## Main table (copied from an165b.out)
| read | right (orig) | orig | mean4 | ordavg | first% |
|---|---|---|---|---|---|
| Question only | 186 | 33.0 | 30.5 | 39.5 | 21.3 |
| Later-Use Memory, M = 8,192 | 215 | 38.1 | 38.7 | 55.5 | 69.5 |
| Random, M = 8,192 | 224 | 39.7 | 40.3 | 54.8 | 64.7 |
| Later-Use Memory, M = 4,096 | 221 | 39.2 | 40.6 | 53.9 | 65.2 |
| Random, M = 4,096 | 220 | 39.0 | 39.3 | 48.2 | 58.3 |
| Later-Use Memory, M = 2,048 | 231 | 41.0 | 40.4 | 51.2 | 61.5 |
| Random, M = 2,048 | 206 | 36.5 | 37.1 | 47.2 | 56.0 |

| difference | orig | flips + / - | mean4 | ordavg |
|---|---|---|---|---|
| Later-Use - Random, M = 8,192 | -1.6 [-4.4, +1.1] | 24 / 33 | -1.6 [-3.4, +0.2] | +0.7 [-2.3, +3.9] |
| Later-Use - Random, M = 4,096 | +0.2 [-3.0, +3.4] | 40 / 39 | +1.3 [-0.8, +3.3] | +5.7 [+2.1, +9.2] |
| Later-Use - Random, M = 2,048 | +4.4 [+0.9, +7.8] | 62 / 37 | +3.3 [+1.3, +5.4] | +4.1 [+0.4, +8.0] |
| Later-Use 4,096 - 8,192 | +1.1 [-1.2, +3.4] | 23 / 17 | +1.9 [+0.6, +3.1] | -1.6 [-3.9, +0.7] |
| Later-Use 2,048 - 8,192 | +2.8 [+0.0, +5.7] | 41 / 25 | +1.7 [+0.0, +3.5] | -4.3 [-7.3, -1.2] |
| Random 4,096 - 8,192 | -0.7 [-3.5, +2.1] | 27 / 31 | -1.0 [-2.7, +0.6] | -6.6 [-9.2, -3.9] |
| Random 2,048 - 8,192 | -3.2 [-6.6, +0.2] | 38 / 56 | -3.2 [-5.2, -1.2] | -7.6 [-11.0, -4.3] |

| change of the lead over Random | orig | mean4 | ordavg |
|---|---|---|---|
| lead at 4,096 - lead at 8,192 | +1.8 [-1.6, +5.0] | +2.9 [+1.0, +4.8] | +5.0 [+1.8, +8.2] |
| lead at 2,048 - lead at 8,192 | +6.0 [+2.0, +9.9] | +4.9 [+2.5, +7.3] | +3.4 [-0.5, +7.3] |
| lead at 2,048 - lead at 4,096 (same job) | +4.3 [+0.7, +7.6] | +2.0 [+0.2, +3.9] | -1.6 [-5.3, +2.1] |

orig = original option order (main score); mean4 = mean accuracy over the 4 cyclic orders; ordavg = option scores averaged over the orders before the argmax
(analysis only); first% = share of first-option answers. Differences: paired, 95% video-level bootstrap, 10,000 draws; flips in the original order. Truth is the first option for 21.3%.

## Verdict
At M = 8,192 the two stores tie; at M = 2,048 Later-Use Memory leads Random in every scoring (+4.4 [+0.9, +7.8] in the original order). The lead appears because Random
loses more when the store shrinks. Supported statement: "the lead appears when the budget is tight". Not supported: "the smaller the budget, the larger the lead"
(with order-averaged scores the lead does not grow from 4,096 to 2,048).

## Limits
- In the original order Later-Use Memory gains as the budget shrinks (38.1, 39.2, 41.0) while its first-option share falls (69.5%, 65.2%, 61.5%): that column mixes the
  model's option preference with what is stored.
- The 8,192 rows come from another job (question only agrees on 99.1% of the questions between the jobs). One benchmark, one model size, one random seed; no decision
  rule was written before the run.
