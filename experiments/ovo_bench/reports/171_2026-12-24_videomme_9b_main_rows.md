# ovo-171: Video-MME main-table rows on Qwen3.5-9B (Later-Use Memory, Random, Recent)

Run 2026-12-11, report written 2026-12-24, Yue (with Claude). No training. Issue #19.

## Setup
Qwen3.5-9B, Video-MME, all 900 videos / 2,700 questions, no subtitles, question at the video end, 2 fps in 1-s chunks, M = 8,192, recent window 1,024, 4 cyclic
option orders. Layout as ovo-161: store in full-attention layers 3 / 7 / 11 / 15 at 2x, layers 19-31 prefix + recent window. Script `m171.py` (md5 25ba6585;
= `m165.py` with the Video-MME data), `m171.slurm`. Phase B runs Later-Use Memory, Random and Recent in one process per video, so differences are paired; phase A
(Later-Use Memory and question only) is a repeat in another job.
Jobs: smokes 36638762, 36638763; phase A 36638764 + resume 36638765; phase B 36638766 (32 parts, all on L40S). First-video check of every part: the stream equals the reference
stream bitwise, 32/32 parts (phase B) and 22/22 (phase A). No out-of-memory; peak 19.9 GB. Analysis `an_main_rows.py 171`, output `results/r171/an171.out`.

## Main table (phase B, copied from an171.out)
| read | right (orig) | orig | mean4 | ordavg | first% | short (orig) | medium (orig) | long (orig) |
|---|---|---|---|---|---|---|---|---|
| Later-Use Memory | 1986 | 73.6 | 73.2 | 75.0 | 22.0 | 81.7 | 74.7 | 64.3 |
| Random | 1928 | 71.4 | 71.5 | 73.7 | 22.6 | 81.7 | 72.8 | 59.8 |
| Recent | 1754 | 65.0 | 64.9 | 67.0 | 21.6 | 81.7 | 61.4 | 51.8 |
| Question only | 1124 | 41.6 | 42.0 | 45.4 | 10.4 | 42.2 | 40.6 | 42.1 |

Truth is the first option for 25.1% of the questions; 900 questions / 300 videos per length group.

| difference | orig | flips + / - | mean4 | ordavg | medium (orig) | long (orig) |
|---|---|---|---|---|---|---|
| Later-Use - Random | +2.1 [+1.1, +3.1] | 127 / 69 | +1.7 [+1.0, +2.4] | +1.2 [+0.3, +2.2] | +1.9 [+0.0, +3.8] | +4.6 [+2.1, +6.9] |
| Later-Use - Recent | +8.6 [+7.1, +10.0] | 316 / 84 | +8.3 [+7.2, +9.4] | +8.0 [+6.5, +9.5] | +13.2 [+10.2, +16.1] | +12.6 [+9.4, +15.7] |
| Later-Use - Question only | +31.9 [+29.7, +34.1] | 1001 / 139 | +31.2 [+29.5, +32.9] | +29.6 [+27.4, +31.7] | +34.1 [+30.1, +38.2] | +22.2 [+18.7, +25.8] |

orig = original option order (main score); mean4 = mean accuracy over the 4 cyclic orders; ordavg = option scores averaged over the orders before the argmax
(analysis only); first% = share of first-option answers. Differences: paired, 95% video-level bootstrap, 10,000 draws; flips in the original order.

## Checks and controls
- Phase A against phase B, Later-Use Memory: 1,978 against 1,986 right, same answer on 98.5% of the questions; noise between jobs is about 0.3 points.
- Short videos fit in the budget: the three bounded reads give the same score there.
- No read of another video's store in this run. Question only is 31.9 points below Later-Use Memory.

## Verdict
Kept, main table. At the same budget Later-Use Memory beats Random by +2.1 [+1.1, +3.1] and Recent by +8.6 [+7.1, +10.0]; the lead over Random comes from the
longer videos (long +4.6 [+2.1, +6.9]).

## Limits
- No DeltaS and no Full KV row of our own on 9B Video-MME. The DeltaS paper's numbers are not on our scale: for the same model and budget it reports Random 63.1 and
  Recency 61.8, we get 71.4 and 65.0. Its DeltaS (69.7) and Full KV (74.5) must not stand next to our rows without saying so.
- One random seed. The script had no separate code review; it differs from the reviewed `m165.py` only in the data, the default
  streams, the row fields and the exit code of a failed check.
