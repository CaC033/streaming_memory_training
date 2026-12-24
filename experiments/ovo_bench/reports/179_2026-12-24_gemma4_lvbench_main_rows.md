# ovo-179 (gemma-1): Later-Use Memory on a second model family, Gemma 4 E4B, LVBench full set

Run 2026-12-08/10, report written 2026-12-24, Yue (with Claude). No training. Issue #10. Which design parts carry over: ovo-176 (gemma-2). Video-MME: ovo-180.

## Setup
google/gemma-4-E4B-it, LVBench, 103 videos / 1,549 questions, 1 frame per second (about 75 tokens), question at the video end, 4 cyclic option orders. Only full-attention
layers 5 / 11 / 17 / 23 own long-range KV (29 / 35 / 41 reuse layer 23's). Later-Use Memory: prefix + store + recent window (1,024), 8,192 entries per owning layer; a token
collects the attention of later frames while it is in the window, the score freezes when it leaves, top entries per KV head are kept; same budget in each owning layer.
Random and Recent: same budget. Native: 32 evenly spaced frames, the processor's default. Full KV: every frame. All reads of a video in one job. Script `gemma1.py`
(commit a905ab6 for this run).
Jobs: 20-video run 36459027 (smoke, failed: check used frames that were not kept), 36459442, 36459804; full 36513055 + 36513056, 36571335, 36571337. The 20 videos are reused.
First-video check of every part: same token ids as the processor, letter logits near the plain Hugging Face forward (0.06-0.38), unlimited budget = Full KV exactly. One part stopped
because the top two letters of its check question were 0.125 apart and the argmax flipped; the argmax condition was then dropped (still recorded) and its videos rerun.
Analysis `an_main_rows.py 179`, output `results/rg1/an179_lvb_full.out`.

## Main table (copied from an179_lvb_full.out)
| read | right (orig) | orig | mean4 | ordavg | first% | 30-60 min (orig) | 60-90 min (orig) | > 90 min (orig) |
|---|---|---|---|---|---|---|---|---|
| Question only | 389 | 25.1 | 24.4 | 23.6 | 43.5 | 24.7 | 25.7 | 25.2 |
| Native, 32 frames | 515 | 33.2 | 34.7 | 36.3 | 25.6 | 36.1 | 30.5 | 31.1 |
| Full KV | 626 | 40.4 | 41.9 | 43.8 | 30.5 | 44.3 | 35.6 | 38.7 |
| Later-Use Memory | 659 | 42.5 | 43.9 | 46.2 | 25.4 | 45.4 | 39.5 | 40.6 |
| Random | 532 | 34.3 | 35.3 | 35.8 | 28.7 | 36.6 | 32.2 | 32.5 |
| Recent | 444 | 28.7 | 29.7 | 30.0 | 25.5 | 31.8 | 25.9 | 25.8 |

Truth is the first option for 24.7%. Questions / videos: 30-60 min 729 / 49, 60-90 min 463 / 30, > 90 min 357 / 24.

| difference | orig | flips + / - | mean4 | ordavg |
|---|---|---|---|---|
| Later-Use - Question only | +17.4 [+13.9, +20.9] | 450 / 180 | +19.5 [+17.0, +22.0] | +22.5 [+18.9, +26.1] |
| Later-Use - Native, 32 frames | +9.3 [+6.8, +11.8] | 310 / 166 | +9.2 [+7.4, +11.0] | +9.9 [+7.4, +12.4] |
| Later-Use - Full KV | +2.1 [+0.1, +4.2] | 165 / 132 | +2.0 [+0.7, +3.4] | +2.4 [+0.3, +4.5] |
| Later-Use - Random | +8.2 [+5.7, +10.7] | 266 / 139 | +8.6 [+6.7, +10.5] | +10.3 [+7.6, +13.1] |
| Later-Use - Recent | +13.9 [+10.7, +17.0] | 359 / 144 | +14.2 [+11.9, +16.6] | +16.2 [+12.9, +19.5] |
| Full KV - Native | +7.2 [+4.5, +9.7] | 284 / 173 | +7.2 [+5.3, +9.0] | +7.5 [+4.8, +10.1] |
| Random - Native | +1.1 [-1.1, +3.3] | 180 / 163 | +0.6 [-1.0, +2.1] | -0.5 [-2.8, +1.9] |

orig = original option order (main score); mean4 = mean accuracy over the 4 cyclic orders; ordavg = option scores averaged over the orders before the argmax
(analysis only); first% = share of first-option answers. Differences: paired, 95% video-level bootstrap, 10,000 draws; flips in the original order.

## Verdict
Kept: the rule carries over to a second model family. Later-Use Memory beats Random by +8.2 [+5.7, +10.7], in every length group, and the native 32 frames by
+9.3 [+6.8, +11.8]. Random only ties the native 32 frames. Against Full KV: level or slightly above (+2.1 [+0.1, +4.2]).

## Limits
- Every video is longer than the positions E4B was trained on (131,072), which may hurt Full KV more than a bounded store; not tested.
- No read of another video's store here; ovo-176 has it (-17.9 points). One model size, one random seed. `gemma1.py` had no separate code review.
- The implementation differs from the Qwen one (layout, tokens per second): compare directions, not sizes.
- The by-length groups in issue #10 used another boundary (742 / 450 / 357 questions); the table here splits at 60 and 90 min of video duration.
