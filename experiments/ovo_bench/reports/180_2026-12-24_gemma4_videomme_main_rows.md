# ovo-180 (gemma-1): Later-Use Memory on Gemma 4 E4B, Video-MME

Run 2026-12-14/16, report written 2026-12-24, Yue (with Claude). No training. Issue #10. Same rule on LVBench: ovo-179.

## Setup
google/gemma-4-E4B-it, Video-MME, all 900 videos / 2,700 questions, no subtitles; everything else as ovo-179 (1 frame per second, question at the video end, 4 cyclic option
orders, 8,192 entries per owning layer 5 / 11 / 17 / 23, recent window 1,024, all reads of a video in one job). Script `gemma1.py --bench videomme` (md5 dd828f3e).
Jobs: smokes 36867821, 36867822; full 36867823 + resume 36867824; reruns 36885621 (part 1), 37027775 (parts 20 and 28). 900/900 videos, no out-of-memory, peak 29.0 GB.
First-video check of every part: same token ids and unlimited budget = Full KV hold exactly in every part. The letter-logit gap to the Hugging Face forward went over its 0.5 limit in
3 of 37 checks (1.10, 0.65, 0.85), always with the same argmax; the limit was raised to 1.5 (user, 2026-12-16) and the stopped parts were rerun.
Analysis `an_main_rows.py 180`, output `results/rg1/an180_vmme.out`.

## Main table (copied from an180_vmme.out)
| read | right (orig) | orig | mean4 | ordavg | first% | short (orig) | medium (orig) | long (orig) |
|---|---|---|---|---|---|---|---|---|
| Question only | 844 | 31.3 | 31.0 | 33.6 | 40.2 | 26.9 | 32.3 | 34.6 |
| Native, 32 frames | 1485 | 55.0 | 54.0 | 56.1 | 23.4 | 64.8 | 51.7 | 48.6 |
| Full KV | 1505 | 55.7 | 55.6 | 57.1 | 26.1 | 66.7 | 53.6 | 47.0 |
| Later-Use Memory | 1527 | 56.6 | 55.9 | 57.6 | 24.3 | 66.6 | 54.3 | 48.8 |
| Random | 1460 | 54.1 | 53.8 | 55.7 | 24.6 | 66.4 | 51.6 | 44.2 |
| Recent | 1365 | 50.6 | 50.4 | 51.6 | 24.1 | 66.2 | 45.6 | 39.9 |

Truth is the first option for 25.1% of the questions; 900 questions / 300 videos per length group.

| difference | orig | flips + / - | mean4 | ordavg | medium (orig) | long (orig) |
|---|---|---|---|---|---|---|
| Later-Use - Question only | +25.3 [+23.0, +27.6] | 909 / 226 | +24.9 [+23.2, +26.7] | +24.0 [+21.7, +26.3] | +22.0 [+18.1, +25.9] | +14.2 [+10.4, +18.1] |
| Later-Use - Native, 32 frames | +1.6 [-0.1, +3.1] | 273 / 231 | +1.9 [+0.8, +3.0] | +1.5 [+0.0, +3.0] | +2.7 [-0.2, +5.7] | +0.2 [-3.0, +3.4] |
| Later-Use - Full KV | +0.8 [-0.2, +1.9] | 110 / 88 | +0.3 [-0.3, +1.0] | +0.4 [-0.6, +1.4] | +0.8 [-1.0, +2.7] | +1.8 [-0.8, +4.3] |
| Later-Use - Random | +2.5 [+1.2, +3.8] | 192 / 125 | +2.1 [+1.3, +3.0] | +1.9 [+0.6, +3.1] | +2.8 [+0.4, +5.1] | +4.6 [+1.4, +7.6] |
| Later-Use - Recent | +6.0 [+4.4, +7.6] | 307 / 145 | +5.5 [+4.3, +6.8] | +6.0 [+4.4, +7.6] | +8.8 [+5.8, +11.9] | +8.9 [+5.6, +12.3] |
| Full KV - Native | +0.7 [-0.9, +2.3] | 257 / 237 | +1.6 [+0.4, +2.7] | +1.1 [-0.5, +2.6] | +1.9 [-1.1, +4.9] | -1.6 [-4.7, +1.6] |
| Random - Native | -0.9 [-2.4, +0.6] | 218 / 243 | -0.2 [-1.2, +0.8] | -0.3 [-1.7, +1.1] | -0.1 [-3.0, +2.7] | -4.3 [-7.1, -1.6] |

orig = original option order (main score); mean4 = mean accuracy over the 4 cyclic orders; ordavg = option scores averaged over the orders before the argmax
(analysis only); first% = share of first-option answers. Differences: paired, 95% video-level bootstrap, 10,000 draws; flips in the original order.

## Verdict
Kept: on Gemma too, Later-Use Memory beats Random (+2.5 [+1.2, +3.8]; long +4.6 [+1.4, +7.6]) and Recent (+6.0 [+4.4, +7.6]) at the same budget. It is level with
Full KV (+0.8 [-0.2, +1.9]) and with the native 32 frames (+1.6 [-0.1, +3.1]; long +0.2 [-3.0, +3.4]).

## Limits
- No clear gain over the native 32 frames on this benchmark; the gain over them is on LVBench (ovo-179, +9.3).
- No read of another video's store in this run. One model size, one random seed. `gemma1.py` had no separate code review.
