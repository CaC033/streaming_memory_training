# ovo-172 Salience-weighted votes and two score corrections, replayed on the T009 videos (T017, 2026-12-13)

## Setup
- Ticket T017 (`tasks/T017_scoring_variants_replay.md`, rules in section 4 written 2026-12-13 before any run); Bryan 2026-12-13:
  "please proceed, I think this is important". Offline diagnostic (judged on the ovo-170 question attention and LVBench evidence
  spans). Qwen3.5-2B, the 20 LVBench videos of the T009 log (ovo-166), 277 questions, 120 units (video, store layer 3/7/11, KV head).
- `m172.py` (punim0478 deeplearn): the T009 stream, read-only logging of in-chunk salience (attention a token gets from the rest
  of its chunk, from the score attention, no causal mask) and of the score with weighted votes: all 1 (check), salience (cap 5x,
  mean 1), top 25% voters, salience shuffled among visual voters (content control), per-cell salience of earlier chunks (position).
- Jobs: publicgpu 36804358 / 36804359 cancelled unstarted; deeplearn smoke 36806740 (stream bitwise = stream100, all-ones votes
  = U max rel. 5.8e-7, weight mean dev. 2.4e-7: pass); full 36806767 (array 0-9, 20/20 videos pass); CPU `an172.py` 36814314
  (`results/r172/an172.out`). Review `reviews/172_review.md` (fixes fc60608 before the smoke). r166 (L40S) and r172 (A100) streams
  differ (drops equal 0.817), so a_young (r166 A log) is compared with the r166 memory (c467b11, before the full analysis).
- Replay checks min 0.99995: pass. Lead recompute (own replay, 2 videos) of attention kept current / salience: 0.2230 / 0.2054,
  0.1322 / 0.1215, equal to an172.

## Results (an172.py, printed table; mean over 20 videos, 95% CI by video-level bootstrap)
Step 0, AUROC for the question's top-1% read tokens: in-chunk salience / chunk mean 0.656; cell average (position only) 0.501;
current score U 0.763. Salience - cell average +0.155 [+0.146, +0.165]. Top-10% salience tokens: evidence enrichment median 1.00
(1,344 question-units); top-5 cells share 0.123 (chance 0.045).

| memory | attention kept | read tokens kept | evidence s kept | top-5 cells |
|---|---|---|---|---|
| current | 0.169 | 0.215 | 0.595 | 0.117 |
| random | 0.035 | 0.035 | 0.942 | 0.053 |
| even spread, by score | 0.100 | 0.128 | 0.921 | 0.142 |
| votes all 1 (check) | 0.169 | 0.215 | 0.595 | 0.117 |
| votes by salience | 0.155 | 0.192 | 0.670 | 0.133 |
| top 25% voters | 0.146 | 0.180 | 0.679 | 0.138 |
| salience shuffled | 0.164 | 0.209 | 0.624 | 0.116 |
| per-cell salience | 0.164 | 0.208 | 0.611 | 0.149 |
| ages 1-2 s half (r166) | 0.168 | 0.217 | 0.580 | 0.115 |
| cell usual subtracted | 0.167 | 0.214 | 0.588 | 0.083 |
| current, r166 log | 0.170 | 0.217 | 0.601 | 0.117 |

| difference | attention kept | evidence seconds kept |
|---|---|---|
| salience - current | -0.014 [-0.017, -0.011] | +0.076 [+0.060, +0.091] |
| top 25% - current | -0.022 [-0.027, -0.018] | +0.084 [+0.065, +0.102] |
| shuffled - current | -0.005 [-0.005, -0.004] | +0.029 [+0.022, +0.039] |
| per-cell - current | -0.005 [-0.006, -0.004] | +0.016 [+0.009, +0.027] |
| salience - shuffled | -0.009 [-0.012, -0.007] | +0.046 [+0.033, +0.061] |
| salience - per-cell | -0.009 [-0.012, -0.007] | +0.059 [+0.046, +0.076] |
| top 25% - shuffled | -0.018 [-0.022, -0.014] | +0.054 [+0.037, +0.071] |
| top 25% - per-cell | -0.018 [-0.022, -0.014] | +0.068 [+0.052, +0.084] |
| cell usual - current | -0.002 [-0.004, -0.000] | -0.007 [-0.014, -0.001] |
| ages 1-2 s half - current (r166) | -0.001 [-0.003, +0.000] | -0.021 [-0.033, -0.011] |
| even spread by score - current | -0.068 [-0.080, -0.058] | +0.326 [+0.285, +0.362] |

| Rule (written before) | Decision |
|---|---|
| step 0: salience carries content beyond position | beyond position |
| a variant keeps >= +0.03 more attention, CI above 0 (salience, top 25%, ages, cell usual) | none (all no) |
| evidence seconds kept drops > 0.05 | no variant |

## Verdict
Diagnostic. In-chunk salience predicts what questions later read well above position (+0.155 AUROC), but not evidence seconds
(enrichment 1.00). No variant passes the attention-kept rule: salience-weighted votes keep less question attention (-0.014) and
more evidence seconds (+0.076), both beyond the shuffled and per-cell controls. No accuracy run (rule not met).

## Limits
20 videos, 2B, one stream per variant (replay, not a rerun); attention-kept target weakly tied to evidence (ovo-170, 1.20);
r166 and r172 streams differ by GPU type, so a_young is compared inside r166 only.
