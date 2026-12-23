# T016 — Does the memory keep the questions' evidence seconds, compared with matched seconds and an even spread in time? (T009 log)

Status: **Done (ovo-169, ovo-170): follow-up T017 done (ovo-172); 9B accuracy test = T018; issue #18 closed 2026-12-23**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC5 stored memory (evidence screen)**
Stage: **approved by Bryan 2026-12-10 ("please proceed"); step 1 rules below written before the run.** Experiment id: **ovo-169**.
Proposer: Bryan (with Claude). Step 1: CPU on the T009 log (`results/r166`). Step 2: one GPU pass (≈ 2 GPU-h), run after step 1. Issue: #18.
Offline diagnostic: uses LVBench evidence annotations; nothing here may be used by a streaming method.

## 0. Why
ovo-168: the later-use score barely picks evidence (top 10% 1.14x, AUROC 0.522), but per-token measures are diluted because the labels
are seconds, not tokens. What matters for answering is whether the memory still holds something from each evidence second when the
question is read. Evidence also sits more often early in videos (ovo-31) and top-scored tokens arrive at larger frame changes (ovo-168),
so a fair comparison matches seconds on age and frame change. Before redesigning the window (idea A/B/C), the screen should say whether
the score keeps evidence better than plain controls; if an even spread in time keeps more, the problem is the score, not the window.

## 1. Prior check
T010 / T011 measure evidence in memory for T004 streams (store logs), with a random-span control, not matched seconds or an even
spread; ovo-29 / ovo-26 (closed: the score and 20-min use do not pick evidence entries); ovo-09 (closed: evidence retention by
description signal); ovo-31 (closed: evidence is biased to early positions). check_loop: ok (WARN: similar to ovo-168, ovo-166).

## 2. Step 1 measures (`experiments/ovo_bench/an169.py`, CPU)
Memory at the end of the video (questions are read at the end): stored tokens + the 8-s recent window; image tokens only. Per unit
(video, store layer, KV head) and LVBench question with a span <= 120 s:
- kept >= 1 (>= 4): share of the question's evidence seconds with at least 1 (4) image tokens in memory;
- matched: the same for non-evidence seconds of the same video in the same stratum (age decile x frame-change tercile), averaged over
  the evidence seconds; gain = kept - matched;
- density: image tokens per evidence second / per other second; top-5 cells share of the memory (fixed-spot check, chance 5/112).
Memories compared (same size per unit, replayed with the code of an166r.py): current score (logged), random keep, even spread in time
(each second the same quota; random inside the second / by the current score inside the second), T012 rules (rank settles,
half-life, per head) and fixed windows 1, 2, 4 s. Per video = mean over units and questions; mean over 20 videos; video-level bootstrap.
Check: replaying the current score reproduces the logged drops (>= 0.999).
Change after the one-video test (2026-12-10, before any full result; rules unchanged): seconds still in the recent window at the end
are left out of every measure (always kept, they made random keep look 3.8x denser on evidence); text share of each memory added.

## 3. Rules (written 2026-12-10 before the run)
| Question | Rule | Meaning |
|---|---|---|
| does the score keep evidence seconds? | current gain (kept >= 1 minus matched) >= 0.05 | yes; else the score keeps evidence no better than seconds of the same age and change |
| score vs even spread | CI of current - even spread (random inside) above 0 / below 0 / across 0 | below 0: an even spread keeps more evidence seconds: fix the score (or spread it) before the window |
| which rules go to a question-answering test | gain >= 0.05 and kept >= even spread (random inside); at most 2, highest gain first | none: no window rule is worth a QA run on evidence grounds |
Descriptive only: no QA run follows without the humans.

## 4. Step 2 (after step 1, ≈ 2 GPU-h): what the question reads, per token
One pass per video on the full cache (no memory limit) of the 20 logged videos, Qwen3.5-2B, 277 questions: per question, attention
from the question tokens onto every video token at the storing layers. Gives a per-token target ("tokens the question reads most",
within and outside the evidence seconds); step 1's memories are then scored on how many of those tokens they keep. Smoke check and
independent review before the run; rules written before it.

## 4b. Step 2 code, checks and rules (written 2026-12-10 before the run; experiment id **ovo-170**)
Code `ovo_bench/m170.py` + `m170.slurm`: full-KV stream (m100lib.stream100, facl 1, no limit, as m152 'full'); reads rd at 4 orders;
at the original order a read-only hook records per store layer (3/7/11) and KV head the question's attention on every token
(`results/r170/<video>.qatt.npz`). Smoke (shortest video, 2 questions): cache length = tokens; every token's chunk and type equal the T009 log; read with
the hook equals the read without; captured rows sum to query heads x suffix tokens (rel. err < 1e-3). Independent review before the run. Review 2026-12-10 (`reviews/170_review.md`): blocking: the streamed full cache recomputes the score attention over the whole
cache every chunk (far too slow on 2-h videos) -> cache built with m90lib.full_encode (as ovo-115); should fix: the row-sum check cannot
fail -> added a check that captured weights x values equal the read's attention output; the T009 check passed when the log was missing
-> now fails, and compares every token's chunk and image/text type. All fixed before the smoke run.
Analysis `an170.py` (CPU), per question and unit, video tokens only (prefix and question tokens left out):
- read tokens = the top 1% of image tokens by the question's attention; attention kept = share of the question's attention on image
  tokens that falls on tokens a memory keeps; read tokens kept = share of read tokens kept. Memories as step 1 (same replay).
- target check: share of the question's attention on its evidence seconds / their share of image tokens (enrichment).
| Question | Rule | Meaning |
|---|---|---|
| is the per-token target meaningful? | median evidence enrichment of question attention >= 2 | below 2: the full-cache 2B question does not look at its evidence; step 2 numbers are descriptive only |
| score vs even spread, on what the question reads | CI of current - even spread (random inside) on attention kept: above 0 / below 0 / across 0 | above 0: the score keeps what the question reads better than spreading, even if it covers fewer seconds |
| does it go with answers? | attention kept, questions the full cache answers right vs wrong (descriptive) | — |
| is there room for a better score? (added 2026-12-10, before the full run; Bryan: "please do") | current attention kept <= 0.50 (mean over videos) | <= 0.50: room; open a CPU-only ticket (T017) replaying 4 variants on the T009 log against this target: fewer votes from ages 1-2 s, each cell's usual attention subtracted, a rarity bonus in time at 2 strengths; one accuracy run only if a variant keeps >= 0.03 more attention than current with CI above 0, and only after asking the humans. > 0.50: little room; no new scoring ticket, one sentence in report 170 |
≈ 2-3 GPU-h (20 videos, full cache, 4 reads per question).

## 5. Deliverables
Report `reports/169_<date>_evidence_screen.md`, ledger row (diagnostic), comment on #18.
