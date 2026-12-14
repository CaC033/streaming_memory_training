# T007 — Check our DeltaS implementation against the authors' code (no GPU)

Status: **Deleted 2026-12-14 (Bryan): the authors never released code (github.com/MaumAI-Company/DeltaS has no commits; created 2026-09-23, checked 2026-12-07 and 2026-12-14). DeltaS in our tables is the team's re-implementation from the paper (ovo-156 `DSorig`); the paper says so.**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Must** · Category (token life cycle): **evaluation, controls and diagnosis**
Stage: **approved by Bryan 2026-12-04; not started.** Proposer: Bryan (with Claude). No experiment id unless a rerun follows.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** Our DeltaS implementation scores and selects tokens as the authors' public code does.
**Why run it.** DeltaS is the main published baseline; a mismatch would weaken every comparison with it.
**Expected.** Same idea, small differences (layer choice, normalisation, chunk boundaries).
| Outcome | Meaning | Action |
|---|---|---|
| no difference that can change accuracy | baseline stands | note in the appendix |
| a difference that can change accuracy | our numbers may understate (or overstate) DeltaS | fix before T003 runs; rerun 2B DeltaS (~5 GPU-h) |
**Order.** Before T003 (its DeltaS stream).

## 1. Why
DeltaS is the paper's main published baseline, reported everywhere as "our implementation of DeltaS". The authors' code is now public:
https://github.com/MaumAI-Company/DeltaS. A difference in how tokens are scored or selected would weaken the central comparison
(Later-Use Memory vs DeltaS, Table 1, Video-MME, appendix table of published baselines).

## 2. What to compare (theirs vs `experiments/ovo_bench/m156.py` `deltas` path and `ovo_stream3.py`)
1. Chunk score: which layers' recurrent state, norm, relative change, any averaging or smoothing.
2. Selection: number of arrival-time spans (ours 4), quota per span, what happens to unused quota, per-layer or shared.
3. Which layers keep tokens and at what size; recent window size; prompt prefix handling.
4. Frame rate, chunk length, tokens per frame, total memory M.
5. Answer extraction (the TODO notes their paper does not say).

## 3. Deliverable
A note `docs/deltas_code_check.md`: one row per item above, columns = theirs (file:line), ours (file:line), same / different, could it
change accuracy. If any difference could change accuracy, propose a rerun ticket (DeltaS with the fix, 2B full LVBench, about 5 GPU-h).
If all match, update Limitations (drop "not verified against the authors' code") and the related TODO line.

## 4. Rules
Clone the repository into a scratch folder, read only (no code from it is run). Note the commit id read.

## 5. Check 2026-12-07 (Yue, with Claude)
`git clone https://github.com/MaumAI-Company/DeltaS` returns an empty repository (no commits). There is no code to compare yet.
Next: check again when the authors publish; until then T003's DeltaS stream uses our implementation as is, and the paper keeps
"our implementation of DeltaS" and the Limitations line ("not verified against the authors' code").
