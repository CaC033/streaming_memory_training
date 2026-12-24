# GPU handoff 2026-12-23: internal notes (team only; the collaborator's runbook is GPU_HANDOFF_2026-12-23.md)

## Job mapping
| Runbook | Internal | Experiment | Parts | Owner of records |
|---|---|---|---|---|
| Job 1 | job A | ovo-161 / T003, 9B main table | 12–31 of 32 (62 videos; part 11 runs on Spartan 2026-12-24) | Bryan |
| Job 2 | job D | ovo-173 / T018, salience-weighted votes on 9B | 23–39 of 40 (47 videos; parts 19–22 finished on Spartan 2026-12-24) | Bryan |
| Job 3 | job E | gemma-3 (rg3), PR #14 two-pass read on Gemma 4 E4B | 20-video subset, then 103 | Yue |
| – | job B | ovo-164 / T006, cost per chunk | runs on Spartan: 2B 37538236, 9B 37538237 (`m164_ab.slurm`) | Bryan |
| – | job C | ovo-163 / T005 | dropped 2026-12-24 (#9) | – |

## Coordination
- When Job 1 starts: cancel Spartan 37038612 (m161k, parts 12–31; part 11 running there). When Job 2 starts: cancel Spartan 36922908 (m173, parts 23–39);
  if the collaborator cannot take Job 2, Spartan's copy stays as the fallback.
- Tracking issue: #20 (created 2026-12-24). Still to confirm with the collaborator: CPU RAM 120 GB per process, video copy, repository
  write access, Gemma licence.
- Merging: copy `handoff_results/job1/r161/lvb/*` into Spartan `results/r161/lvb/` (and logs), `job2/r173/...` into `results/r173/`;
  check every file (CHECK lines in the video rows, counts per part, GPU names) before analysis; then report, ledger row, RUNNING.
  Job 3: Yue's side copies, checks and writes the records.

## Job 3 (gemma-3): how the result is read (written by Yue before any run)
Full set only, `raw - plain`, mean of the 4 option orders, 95% video-level CI.
| Outcome | Meaning |
|---|---|
| gain on our store, and larger than on the random store (both CIs above 0) | the read transfers and suits our memory: discuss as an add-on, confirm on Video-MME |
| gain on either store, no clear difference between them | the read transfers, but any baseline can use it: at most a side note |
| no CI above 0 | no measurable gain on Gemma: do not call the read cross-model |
Context: on Qwen3.5-9B the read adds +1.6 points on our store (ovo-175) and +1.6 on a random store (ovo-177), so there it is a generic read. Reads: plain, raw, raw_nogate, sub, sub_ts (PR #14 as shipped), other (control).
Code reviewed in `experiments/ovo_bench/reviews/gemma3r_review.md`; smoke passed on Spartan 2026-12-23 (job 37512147, L40S, 2.5 min, peak 20.3 GB).
