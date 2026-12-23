# ovo-178 Evidence kept, question use and crowding on the 2B window-sweep memories (T010, T011, T013; CPU, 2026-12-24)

## Setup
- CPU only, on the ovo-162 outputs (Qwen3.5-2B, full LVBench, 11 scoring rules in one job; `results/r162/lvb/<video>.store.npz`:
  second of every stored entry per stream, layer, KV head; `.qatt.npz`: question attention per second, base stream). Bryan approved
  2026-12-24 (T010 "please do", T011 step 1 "sure", decisions below with authority delegated by Yue for the night).
- Scripts: `an_evkept.py` (837d2087…, T010 + T013 screen, written 2026-12-05), `an_qatt.py` (4698cc70…, T011 step 1), `an178.py`
  (a76226a2…, exact T013 median). CPU jobs 37538468 (an_evkept, 7 min), 37538763 (an_qatt); 37538467 cancelled before start.
  Outputs copied to `results/r178/` (an_evkept.out, an_qatt.out, an178.out). Rules: T010 / T011 / T013 section 0 (2026-12-05).
- Check (T010 section 6): stored entries per layer and head in `.store.npz` == `old_per_layer` of the video row, 6,798 / 6,798.

## T010: evidence seconds kept at question time (1,547 questions with evidence times)
| rule | evidence kept | random span | ratio | entries per evidence s (random) | kept - base [95% CI] | 4-order acc |
|---|---|---|---|---|---|---|
| base (8 s, frozen) | 0.699 | 0.655 | 1.07 | 5.9 (4.2) | - | 45.7% |
| arrival (own frame) | 0.846 | 0.814 | 1.04 | 5.6 (4.2) | +0.147 [+0.135, +0.158] | 45.7% |
| w1 / w2 / w4 / w16 | 0.740 / 0.716 / 0.704 / 0.711 | | 1.06-1.08 | 5.8-6.0 | +0.042 / +0.017 / +0.005 / +0.013 | 45.9-46.1% |
| rank_settles / halflife / per_head | 0.695 / 0.708 / 0.704 | | 1.06-1.08 | 5.8-6.1 | -0.004 / +0.010 / +0.006 | 45.3-46.1% |
| sum (H2O-style) | 0.527 | 0.394 | 1.34 | 9.3 (3.9) | -0.172 [-0.195, -0.149] | 44.6% |
| rescore | 0.417 | 0.433 | 0.97 | 3.3 (3.8) | -0.281 [-0.305, -0.257] | 29.6% |

Per question across rules, evidence kept vs 4-order accuracy: mean correlation +0.204 (1,241 questions). sum vs base: questions where
sum keeps less evidence (942) -4.49 points, more (373) +4.89. arrival keeps more on 1,141 questions at -0.02.

## T011 step 1: how much of the memory a question reads (base, store layers 3/7/11, medians over 1,549 questions)
Share of question attention on video entries 0.302 (prompt prefix 0.066). Seconds covering 50 / 80 / 90% of it: 89 / 448 / 831 of
3,626; k(0.1) = 0.656 of the entries in memory. Evidence share 0.122 vs random span 0.083 (ratio 1.47); the top-k(0.1) seconds include
an evidence second for 0.900 of questions. Correct / wrong: evidence share 0.150 / 0.100, random 0.103 / 0.067.

## T013 screen: crowding (an_evkept.py, an178.py)
Busiest 10% of seconds in memory hold, base: median 0.40007 [95% video bootstrap 0.3929, 0.4086] (618 layer-head-video units, 35 of
103 videos >= 0.40); other rules 0.377-0.402, sum 0.494, rescore 0.596. Entries per evidence second, base: right 6.68, wrong 5.10.

| Rule (written 2026-12-05) | Decision |
|---|---|
| T010: winner keeps more evidence and kept evidence predicts answers | partly: rules that lose evidence (sum, rescore) lose answers; among tied rules more evidence (arrival +0.147) gives no gain |
| T011: k(0.1) <= 25% of entries -> test step 2 | 0.656: no step 2 |
| T013: busiest 10% >= 0.40 and wrong answers keep less evidence -> step 2 | on the threshold (CI 0.393-0.409 spans 0.40): not measurable; no step 2 (Bryan 2026-12-24) |

## Verdict
Diagnostic. The memory keeps question evidence only slightly above chance (ratio 1.07); keeping more evidence seconds does not by
itself raise accuracy, but rules that drop evidence lose answers. Questions read widely, not a few seconds (no step 2 for T011).
Crowding sits on the T013 threshold: not measurable, rarity bonus not built.

## Limits
2B only; one run; evidence times are LVBench annotations; question-time read only at the video end; T013's right/wrong split has no
difficulty control.
