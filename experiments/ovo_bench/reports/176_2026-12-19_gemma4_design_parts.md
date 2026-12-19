# ovo-176 (gemma-2): which parts of the Later-Use Memory design carry over to Gemma 4 E4B — LVBench full set

2026-12-19, Yue (with Claude). No training. Issue #10 (comment 2026-12-19). Follows gemma-1 (rule beats Random / Recent on Gemma).

## Setup
google/gemma-4-E4B-it, LVBench 103 videos / 1,549 q, 1 frame per second, question at the video end, 4 cyclic option orders,
M = 8,192 per owning full-attention layer (5 / 11 / 17 / 23; 29 / 35 / 41 reuse layer 23's K/V), recent window 1,024.
Five streams per video in one job (`gemma2b.py` md5 369d78ba, `gemma2b.slurm`, `an_gemma2.py`):
ours (score frozen on leaving the window; top-k per owning layer and KV head; same budget in each owning layer);
age (score keeps accumulating, divided by age); shared (one selection for all owning layers and KV heads);
first2 (store only in layers 5 and 11 at 2x = the Qwen layout rule as is); mid2 (store only in 11 and 17 at 2x; picked on the
pilot's questions, analysis only). Reads on the ours cache: another video's store in the same slots (ours.other); store hidden
in one owning layer (h5 / h11 / h17 / h23; h23self = layer 23 only; hlate = 29 / 35 / 41 only); all hidden (hall); Q = question only.

Jobs: smoke 37075512; pilot 37075513 (20 videos, 1.93 GPU-h); smoke 37079884 FAILED in the new layout check (a comment had
disabled the attention capture; fixed before any full part started), smoke 37082477 passed; full 37079885 (array 0-34, 35/35
COMPLETED, 25.7 GPU-h). 37079668 cancelled 2 min after start (nothing written). 35/35 parts pass their first-video checks;
103/103 videos have a donor video. Review: `reviews/gemma2_review.md`. Output `results/rg2/lvb_full/`, table `results/rg2/an_full.out`.

## Main table (copied from an_full.out; points; first% = share of first-option answers, truth 24.7%)
```
read               n   orig  mean4 ordavg first%
Q               1549   24.7   24.1   23.4   43.6
ours            1549   42.4   43.8   45.6   25.4
ours.other      1549   24.5   25.3   24.5   26.8
ours.hall       1549   26.1   27.4   27.2   22.3
age             1549   38.6   39.7   41.3   28.7
shared          1549   39.2   40.4   42.0   27.8
first2          1549   29.4   31.4   31.1   24.0
mid2            1549   41.6   42.3   44.4   28.2
ours.h5         1549   39.8   41.7   44.0   25.6
ours.h11        1549   38.1   39.1   41.2   26.9
ours.h17        1549   30.9   32.2   34.2   19.6
ours.h23        1549   43.5   44.3   46.2   27.7
ours.h23self    1549   43.4   44.2   46.2   28.5
ours.hlate      1549   42.7   44.3   45.6   26.0
```
Read minus ours, 95% video-level bootstrap (10,000 draws), flips = read right & ours wrong / the reverse (original order):
```
ours.other  orig  -17.9 [-21.0, -14.8]  mean4  -18.5 [-20.9, -16.2]  flips +158 / -435
ours.hall   orig  -16.3 [-19.1, -13.4]  mean4  -16.4 [-18.5, -14.3]  flips +139 / -392
age         orig   -3.8 [ -5.8,  -1.8]  mean4   -4.1 [ -5.5,  -2.8]  flips +102 / -161
shared      orig   -3.2 [ -4.9,  -1.6]  mean4   -3.4 [ -4.8,  -2.1]  flips +100 / -150
first2      orig  -13.0 [-15.9, -10.1]  mean4  -12.4 [-14.5, -10.2]  flips +129 / -331
mid2        orig   -0.8 [ -2.6,  +1.0]  mean4   -1.5 [ -2.7,  -0.2]  flips +120 / -133
ours.h5     orig   -2.6 [ -4.1,  -1.0]  mean4   -2.1 [ -3.0,  -1.3]  flips +54 / -94
ours.h11    orig   -4.3 [ -6.4,  -2.2]  mean4   -4.7 [ -6.1,  -3.4]  flips +108 / -175
ours.h17    orig  -11.5 [-14.4,  -8.5]  mean4  -11.6 [-13.6,  -9.6]  flips +134 / -312
ours.h23    orig   +1.1 [ -0.1,  +2.3]  mean4   +0.5 [ -0.1,  +1.2]  flips +53 / -36
ours.hlate  orig   +0.3 [ -0.9,  +1.4]  mean4   +0.5 [ +0.0,  +1.0]  flips +39 / -35
```
With all stores hidden as the reference (`an_full_ref_hall.out`): ours.other -1.5 [-3.9, +0.8] (mean4 -2.1 [-3.6, -0.6]).
Lead check from the per-question files (original order, right of 1,549): ours 657, shared 607, first2 455, age 598, ours.other 380.

## Controls
Content: another video's store is no better than no store (24.5 vs 26.1) and 17.9 below the own store. All streams and reads
of a video are in one job, so every difference is paired. `ours` reproduces gemma-1 (42.4 vs 42.5).

## Verdict
Kept on a second model family: freezing the score (age -3.8) and selection per layer and KV head (shared -3.2).
Layer 23's store can be hidden without loss (interval includes 0: not a gain). The Qwen layout rule "first half of the storing
layers at 2x" does not transfer (first2 -13.0); mid2 gives no gain over the equal split.

## Limits
One benchmark. Not corrected for multiple comparisons. Sharing was tested across layers and heads together only. mid2 was
chosen on pilot questions. The full run (25.7 GPU-h) is above the 20 GPU-h line; the estimate at approval was 22-24.
