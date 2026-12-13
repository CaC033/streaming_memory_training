# T017 — Better later-use score: salience-weighted votes and two score corrections, replayed on the T009 videos

Status: **Done (ovo-172, reports/172_2026-12-13_salience_weighted_votes.md): salience carries content beyond position; no variant keeps more question attention; no accuracy run**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC2 scoring signal**
Stage: **approved by Bryan 2026-12-13 ("please proceed, I think this is important"); rules below written before any run.** Experiment id: **ovo-172**.
Proposer: Bryan (with Claude). One GPU re-log (≈ 1 GPU-h, 20 videos, 2B) + CPU replay. Offline diagnostic: uses the ovo-170 question
attention and LVBench evidence spans to judge memories; nothing here may be used by a streaming method except the scores themselves,
which are online.

## 0. Why
ovo-170: the current score keeps 0.170 of what questions read on the full cache (room rule <= 0.50 met → this ticket). ovo-168: the top
of the score points to evidence only weakly (AUROC 0.522). Today every token of a new chunk votes equally when it scores the tokens in the
recent window (≈ 115 tokens per chunk, 128 sampled queries, so all of them). Idea (e, Bryan 2026-12-13): let the tokens that matter
*inside* the new second vote more. The score attention has no causal mask (`att_` in `m90lib.py`: plain softmax over all cached keys,
the new chunk included), so each token's in-chunk salience is already computed and is not biased by reading order.

## 1. Prior check
No ledger row weights voters (all equal votes since the frozen later-use score, ovo-06). ovo-168 (score tail, position check below
rule), ovo-169 / ovo-170 (targets used here), ovo-166 / T012 (window rules, not vote weights), T004 "own chunk only" stream (salience as
the token's own score, not as vote weights; ovo-162 running). Rarity bonus (T016 4b variants c, d) is LC4 ranking at the cut-off,
blocked at level 1 (T013): left out here. `check_loop.py --groups`: ok, direction LC2 scoring signal level 2; WARN similarity to
ovo-168 / ovo-166 / ovo-170 (the diagnostics this builds on).

## 2. Hypothesis and controls
Claim: votes weighted by in-chunk salience select past tokens that questions later read better than equal votes. Tests the scoring
signal (the "later use" premise: which later queries count), not the window. Content control: the same weights shuffled among the
chunk's visual tokens (same weight spread, no content); position control: each voter's cell-average salience over earlier chunks.

## 3. Variants (all online; same memory size per unit, replayed as an166r.py / an170.py)
- current: logged U.
- e_sal: voter weight = in-chunk salience / chunk mean over visual voters, capped at 5, rescaled to mean 1 (text voters 1).
- e_top: only the top 25% visual voters by salience vote (weight 4), other visual voters 0, text voters 1.
- e_shuf: e_sal weights permuted among visual voters (content control). e_cell: causal per-cell mean salience (position control).
- e_one: all weights 1 (check: must reproduce U, max rel. diff < 1e-4).
- a_young: votes at ages 1-2 s count half (from the r166 A log).
- b_cell: U minus the running mean U of earlier-exited tokens at the same cell (same unit; text tokens: text mean) (r166 log).
- references: random keep, even spread by score inside each second (ovo-170 numbers reproduced).

## 4. Measures and rules (`an172.py`, CPU)
Step 0, does in-chunk salience mean anything (per unit, image tokens that left the recent window, ovo-170 questions):
- AUROC of salience for the question's top-1% read tokens, vs the token's cell-average salience (position only).
  Rule: CI of (salience − cell average) above 0 → "salience carries content beyond position"; else "position only".
- descriptive: evidence enrichment of the top-10% salience tokens (spans <= 120 s); top-5 cells share of the top 10% (chance 5/n cells).
Step 1, replay (memory at the end of the video; per video = mean over units and questions; 20 videos; video-level bootstrap):
attention kept and read tokens kept (ovo-170), evidence seconds with >= 1 image token in memory (ovo-169), top-5 cells share.
| question | rule | then |
|---|---|---|
| does a variant keep more of what questions read? | attention kept − current >= +0.03 and CI above 0 | candidate for one accuracy run (full LVBench, 2B, inside one job with the current score), **only after asking both humans** |
| for e_sal / e_top: is it content? | also CI of (variant − e_shuf) and (variant − e_cell) above 0 | else: report as "any re-weighting" / "position", not a candidate |
| does it concentrate memory further? | evidence seconds kept drops by > 0.05 vs current | flag it next to the attention result (a trade-off, not a kill) |
| target reminder | ovo-170 target evidence enrichment 1.20 (< 2) | a gain is a gain on what questions read, not proven evidence |

## 5. Runs and outputs
- `experiments/ovo_bench/m172.py` (m166.py stream with its logging replaced by the above; read-only; bitwise = stream100 in the smoke),
  `m172.slurm`, `an172.py`; results `results/r172_smoke` (1 video), `results/r172` (20 videos, 10 parts); under punim0478
  (checkout `/data/gpfs/projects/punim0478/bryan/smt_dev`, model and env from `bryan/T001`, as T009).
- Smoke checks (exit non-zero if any fails, full run waits on it): stream bitwise equal to stream100; e_one = U (rel. < 1e-4); voter
  weights have mean 1 over visual voters (|dev| < 1e-4).
- Independent review of m172.py / an172.py against m166.py / an170.py before the full run.
- Report `reports/172_<date>_salience_weighted_votes.md`, ledger row (diagnostic), comment on the issue.
