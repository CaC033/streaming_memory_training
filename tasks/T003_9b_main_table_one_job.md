# T003 — Qwen3.5-9B main-table rows in one job (full LVBench)

Status: **In progress by Bryan (with Claude): 2026-12-24: 38/103 videos done on Spartan (parts 0-10); parts 11-31 = job A of tasks/GPU_HANDOFF_2026-12-23.md**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Must** · Category (token life cycle): **evaluation, controls and diagnosis**
Stage: **approved by Bryan 2026-12-04; started 2026-12-11 (Bryan: "this is important, we should start asap"): T007 no longer blocks it, DeltaS runs from the team's re-implementation (ovo-156 `DSorig`) and the paper notes that the authors' code is not public (their repository was empty on 2026-12-07); smoke and independent review before the full run.** Experiment id: **ovo-161** (claim it in
`experiments/RUNNING.md` before submitting). Proposer: Bryan (with Claude). Evaluation only, no training.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** On 9B, Later-Use Memory beats Random, Newest only and DeltaS at the same memory, paired in one job, and it uses this video's
content (another video's memory in the same slots loses accuracy).
**Why run it.** Table 1's 9B rows come from an older pipeline and separate jobs; a reviewer can reject an unpaired main table.
**Expected.** Later-Use near 874 (56%, ovo-70); Random a few points lower (2B gap: +78 questions); Newest only and DeltaS clearly lower
(older 9B store: 38.3% and 47.8%); other video about 20 points lower (older store: −21.8).
| Outcome | Meaning | Action |
|---|---|---|
| Later-Use above every control, intervals exclude 0; other video clearly lower | main claim holds on 9B with a paired table | replace Table 1's 9B rows |
| Later-Use ≈ Random (interval includes 0) | the score's advantage is small at 9B; the claim becomes size-dependent | report as is; ask both humans before changing the claim |
| DeltaS ≥ Later-Use | either DeltaS is stronger at 9B or our re-implementation differs from the authors' (their code was never released; T007 deleted 2026-12-14) | report, with the protocol note |
| other video ≈ own video | the stored entries are not what answers the questions | stop: the method's premise fails; humans decide |
**Order.** T007 (DeltaS code check) must finish first, so the DeltaS stream in this job is the right one. *Changed 2026-12-11 (Bryan): T007 is blocked (empty repository), so the job runs with the team's re-implementation; if the authors publish code, T007 compares it afterwards and only the DeltaS row would be rerun.*

## 1. Why (proposer's explanation)
The 9B column of the paper's main LVBench table (Table 1) combines several jobs from an older pipeline (a store in all layers, one
ranking shared across layers and heads; ovo-03, ovo-70). The caption has to say "not paired", and the 9B other-video control
(−21.8 points) also comes from that older store (ovo-03). This run gives every 9B row of Table 1 paired, in one job, with the store the
paper describes, plus a content control on that same store.

## 2. Prior check (AGENTS.md §4.1)
- ovo-03: 9B, older all-layer grouped store: store − another video's store +21.8 [+19.1, +24.6]; store − DeltaS (our implementation) +6.8.
- ovo-70: 9B early-layer layout (current method) 874 / 1,549 = 56.4%; no Random / Recent / DeltaS / other-video in that job.
- ovo-66b: 9B per-head vs shared, full LVBench, 3 streams per video = 23.80 GPU-h (cost reference).
- ovo-150 / ovo-156: the same four rows on 2B in one job (script this copies).
- `check_loop.py` output: to paste here before submitting (not run locally: needs the records on Spartan).

## 3. Hypothesis
On 9B, Later-Use Memory beats Random, Recent and DeltaS at the same size, paired within one job, and replacing its stored entries with
another video's (same count, re-rotated to the same positions) loses accuracy. The other-video read separates "content of this video"
from "any stored entries in those slots". Tests: the main claim's 9B rows; no change to the method.

## 4. Settings
- Model Qwen3.5-9B (`MEMC_MODEL`), frozen; 2 fps, 1-s chunks; M = 8,192 per full-attention layer incl. recent window 1,024.
- Full LVBench: 103 videos, 1,549 questions; 4 cyclic option orders, original order is the main score.
- Per video, one job, same seed, four streams:

| Row | Layout | Which entries are kept |
|---|---|---|
| Later-Use Memory (`base`) | store in layers 3/7/11/15 at 2x; 19/23/27/31 prompt prefix + recent window | later-use score, top-k per (layer, KV head) |
| Random (`Brand`) | same as base | random score drawn once per entry |
| Recent (`Brec`) | same as base | newest entries |
| DeltaS, our implementation (`DSorig`) | all 8 layers at 1x | chunk state-change score, 4 equal arrival-time spans (ovo-156) |

- Extra read on the base stream: `other` = stored entries replaced by the previous video's base store (first video of each part: the
  second video, done by re-streaming its base at the end); prefix, recent window and Gated DeltaNet state stay the video's own.
- Question only (`Q`) read as in ovo-156.

## 5. Code and commands (all in `experiments/ovo_bench/`)
- `m161.py` = `m156.py` + variant list, kept-token ids returned by `stream150`, donor store save/load and the `other` read.
- `m161s.slurm` (smoke: shortest video, 3 questions, outputs under `results/r161_smoke/`), `m161.slurm` (32 parts, 3.5 h each).
- Before `sbatch`: `mkdir -p results/r161/logs`.
- Donor stores are written to `results/r161/donor/<video>.pt` (about 0.3 GB each) and removed when a part has finished.

## 6. Checks before the full run
1. Smoke `CHECK` line: `stream150_base_eq_stream100` true; `C_zero_bias_eq_base` 3/3; **`other_self_eq_base` 3/3** (the other read
   with the video's own store as donor equals the base read: tests the swap and re-rotation path).
2. Independent code review (AGENTS.md §4.4): someone who did not write `m161.py` compares it with `m156.py` and `ovo_stream4.py`
   (`other_store`). Needs a human to start it.
3. The 9B Later-Use Memory count should be close to ovo-70 B1 (874 / 1,549); a gap above ~2 points means the pipelines differ.
4. Added 2026-12-11 after the review (before any run): shifted self read `other_shift_eq_base` 3/3 and `other_shift_maxdiff` < 0.1 (own store as donor with positions moved by 500 and keys pre-rotated by 500: the swap must undo a real shift). Review: `reviews/161_review.md` (ready after fixes; nothing blocking). Smoke 36627571; full run 36629070 queued with afterok on the smoke job. Smoke result 2026-12-11 (L40S, 9:44): all answers equal (stream 3/3 checks, other_self 3/3, other_shift 3/3, zero bias 3/3) but other_shift_maxdiff 0.125 > 0.1, so pass = false. 0.125 is one bf16 step for letter scores in 16-32 (two key rotations in bf16); the 0.1 limit was set below one step. The exit code 3 did not reach SLURM (m161s.slurm ends with an echo), so afterok was met; full run 36629070 put on hold (scontrol hold) before it started. Bryan 2026-12-11 "please proceed": limit set to <= 0.25 (2 bf16 steps) in m161.py, which every part checks on its first video; m161s/m161.slurm now pass the exit code on; full run 36629070 released.

## 7. Resources
- Estimate: ovo-66b rate (0.096 GPU-h per video per stream) × 4 streams × 103 videos ≈ **40 GPU-h**, plus 32 base re-streams
  for the first videos (≈ 3 GPU-h). Above 20 GPU-h: needs a human's approval (AGENTS.md §5); approved by Bryan 2026-12-04.
- Excluded on purpose: Full KV (exists, 1,533 q, separate job; would add about 50 GPU-h and may need two GPUs).

## 8. Deliverables
Report `reports/161_<date>_9b_main_table_one_job.md`; ledger row; table: rows = settings, accuracy, Later-Use Memory minus row
[95% video-level bootstrap], questions flipped each way; paper Table 1 9B column and the content-control sentence updated.

## 9. Decisions still open
- Who starts the independent code review: Claude starts it 2026-12-11 (Bryan asked to start T003 asap), as for ovo-166 / ovo-170.
- Runs under punim0478 (`smt_dev` checkout, `T001/models/Qwen3.5-9B`); job files take path overrides (2026-12-11, as m162.slurm), defaults unchanged.
