# ovo-165: LongVideoBench validation on Qwen3.5-2B

Run 2026-12-07/08, report written 2026-12-24, Yue (with Claude). No training. Issue #10. For the appendix (AGENTS section 8).

## Setup
Qwen3.5-2B, LongVideoBench validation, all 1,337 questions / 753 videos, vision only (no subtitles), question at the video end, M = 8,192, 4 cyclic option orders.
Six reads per video in one job (paired): Full KV, question only, Recent, Random, DeltaS (our reimplementation, ovo-156), Later-Use Memory (no segments).
Scripts `m165.py`, `m165q.py`, `m165.slurm`; reviewed before the run (ready with minor fixes, applied; note in RUNNING.md).
Jobs: smokes 36295539 (failed: import error in the environment), 36296330, 36297662; 36305174 (two of the six reads only, not used here); full 36351208 (36 parts, all
COMPLETED). First-video check of every part: stream equals the reference stream bitwise and Full KV evicts nothing: all pass. No out-of-memory.
Analysis `an_main_rows.py 165`, output `results/r165/an165.out`.

## Main table (copied from an165.out)
| read | right (orig) | orig | mean4 | ordavg | first% | 8-15s (orig) | 15-60s (orig) | 3-10min (orig) | 15-60min (orig) |
|---|---|---|---|---|---|---|---|---|---|
| Full KV | 642 | 48.0 | 47.6 | 61.6 | 53.9 | 63.5 | 66.9 | 52.7 | 33.7 |
| Question only | 445 | 33.3 | 32.4 | 40.7 | 20.3 | 33.9 | 34.9 | 33.0 | 32.8 |
| Recent | 607 | 45.4 | 45.6 | 56.0 | 56.2 | 64.0 | 68.0 | 43.7 | 33.5 |
| Random | 673 | 50.3 | 50.8 | 62.8 | 51.9 | 64.0 | 68.0 | 51.2 | 39.7 |
| DeltaS (reimpl.) | 659 | 49.3 | 49.7 | 59.7 | 50.5 | 63.5 | 66.9 | 49.8 | 38.8 |
| Later-Use Memory | 667 | 49.9 | 50.4 | 62.8 | 53.6 | 64.0 | 68.0 | 51.9 | 38.1 |

Truth is the first option for 21.8%. Questions / videos: 8-15 s 189 / 186, 15-60 s 172 / 172, 3-10 min 412 / 207, 15-60 min 564 / 188.

| difference | orig | flips + / - | mean4 | ordavg | 3-10min (orig) | 15-60min (orig) |
|---|---|---|---|---|---|---|
| Later-Use - Full KV | +1.9 [+0.1, +3.7] | 83 / 58 | +2.8 [+1.7, +3.9] | +1.2 [-0.3, +2.7] | -0.7 [-3.4, +2.2] | +4.4 [+0.7, +8.0] |
| Later-Use - Question only | +16.6 [+13.1, +20.1] | 393 / 171 | +18.1 [+16.0, +20.1] | +22.1 [+19.1, +25.2] | +18.9 [+13.3, +24.7] | +5.3 [-0.2, +10.6] |
| Later-Use - Recent | +4.5 [+2.5, +6.5] | 118 / 58 | +4.8 [+3.5, +6.2] | +6.8 [+4.7, +8.9] | +8.3 [+3.9, +12.7] | +4.6 [+1.1, +8.0] |
| Later-Use - Random | -0.4 [-1.9, +1.1] | 45 / 51 | -0.3 [-1.2, +0.6] | +0.0 [-1.6, +1.6] | +0.7 [-2.2, +3.9] | -1.6 [-4.4, +1.1] |
| Later-Use - DeltaS (reimpl.) | +0.6 [-1.1, +2.2] | 67 / 59 | +0.7 [-0.3, +1.8] | +3.1 [+1.4, +4.9] | +2.2 [-0.7, +5.3] | -0.7 [-4.1, +2.5] |

orig = original option order (main score); mean4 = mean accuracy over the 4 cyclic orders; ordavg = option scores averaged over the orders before the argmax
(analysis only); first% = share of first-option answers. Differences: paired, 95% video-level bootstrap, 10,000 draws; flips in the original order.

## Reading
- In the 15-60 min group the 2B model mostly answers the first option (Later-Use Memory 69.5%, truth 21.3%; ovo-165b table), as on LVBench (ovo-167: a limit of the 2B
  model, not of the read code). The original-order scores of that group mostly show how strongly a read prefers the first option.
- With order-averaged scores Later-Use Memory still ties Random (+0.0 [-1.6, +1.6]) and leads DeltaS (+3.1 [+1.4, +4.9]).

## Verdict
No lead over Random on LongVideoBench at M = 8,192: -0.4 [-1.9, +1.1] in the original order. Later-Use Memory beats Recent (+4.5 [+2.5, +6.5]) and ties DeltaS
(+0.6 [-1.1, +2.2]). ovo-165b tests smaller budgets.

## Limits
One model size, one random seed; no read of another video's store. 5-option questions are read under 4 of their 5 cyclic orders. LongVideoBench is out of scope for
the main claims (Bryan, 2026-12-23) and is named as a limitation.
