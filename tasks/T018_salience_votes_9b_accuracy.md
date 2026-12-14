# T018 — Salience-weighted votes on Qwen3.5-9B: accuracy on full LVBench, paired with today's score

Status: **In progress by Bryan (with Claude): approved 2026-12-14 ("please do"), up to ≈ 46 GPU-h; streams batched in one forward if the smoke shows ≥ 1.5x speed and the same answers, else one after another**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC2 scoring signal**
Stage: **proposed 2026-12-14 by Bryan (with Claude) after ovo-172; scope set by Bryan: 9B, full LVBench, today's score in the same job; top-25% voters added by Bryan (voter-side, REFOCUS-inspired) with its own random-25% control.**
Experiment id: **ovo-173** (claim in `experiments/RUNNING.md` before submitting). Evaluation only, no training.

## 0. Claim, expected result, and what each outcome means (written before any run)
**Claim.** Weighting each new token's vote by its in-chunk salience (attention it receives from the rest of its own second) makes the
later-use score keep memory that answers more questions than equal votes, and the gain comes from which tokens are salient (the same
weights shuffled among the chunk's tokens do not give it).
**Why run it.** ovo-172 (2B replay, 20 videos): salience carries content beyond position (AUROC +0.155 [+0.146, +0.165]); salience votes
replace 25% of the stored memory (shuffled 17%), bring in moments today's memory lacks (23% new seconds vs 13%), keep +0.076 evidence
seconds [+0.060, +0.091] but -0.014 question attention [-0.017, -0.011]. The two proxies disagree; only accuracy decides. 2B's
first-option preference (ovo-167) and its tie with Random (ovo-153) make 2B unsuited to decide; 9B is (ovo-171: +2.1 over Random).
**Expected.** Small: within about ±1.5 points overall; any gain larger on the longer videos, where the memory changes most.
| Outcome (original order, 9B) | Meaning | Action |
|---|---|---|
| salience − today CI above 0 **and** salience − shuffled CI above 0 | salience votes help, and it is content | method change proposed to both humans (Yue too: current method); T005-style confirmation on Video-MME |
| salience − today CI above 0, salience − shuffled CI includes 0 | any re-weighting of votes helps, not salience | report as such; no method change |
| point estimate > 0, CI includes 0 | not measurable at this size | report count and CI, flips each way; no method change |
| salience − today CI below 0 | evidence-second coverage does not pay; question attention is the better proxy | close the vote-weighting line (closed.md) |
Top 25% voters (Bryan, 2026-12-14; voter-side, inspired by REFOCUS; the key-side REFOCUS-style score of ovo-166 kept 0.997 of the
memory and was left out): same table with `top` in place of salience and `rand25` in place of shuffled (fewer voters alone).
ovo-172 replay: `top` kept 0.683 of today's memory, -0.022 question attention, +0.084 evidence seconds.
Secondary (stated now, not deciding): the longer half of the videos (by length) and per question type; order-averaged accuracy.

## 1. Prior check
ovo-172 (2B replay, above); ovo-170 (question attention kept is a weak proxy: right/wrong 0.169/0.172); ovo-169 (score keeps 40 points
fewer evidence seconds than an even spread); ovo-162 (window sweep, 2B, accuracy pending); ovo-06 / ovo-155 (unfrozen scores lose).
No accuracy run has weighted voters. `check_loop.py --groups` (2026-12-14): ok, LC2 scoring signal not blocked (latest failed run 1: ovo-172); WARN similarity to
ovo-172 (0.32), ovo-170, ovo-166 (the diagnostics this builds on).

## 2. Settings
Qwen3.5-9B (`MEMC_MODEL`), frozen; 2 fps, 1-s chunks; M = 8,192 incl. recent window 1,024; layout from the model config as ovo-161
(store 3/7/11/15 at 2x, 19/23/27/31 prefix + recent window); top-k per (layer, KV head). Full LVBench, 103 videos, 1,549 questions;
4 option orders, original order main (9B has no first-option preference, ovo-171). Same seeds and video split as ovo-161.
| Stream (one job, per video) | Votes when a new chunk scores the tokens in the recent window |
|---|---|
| `base` (today's score) | every token of the new chunk votes 1 |
| `sal` | visual voters weighted by in-chunk salience / chunk mean, capped at 5, rescaled to mean 1; text voters 1 (= ovo-172 `sal`) |
| `shuf` (content control for `sal`) | the `sal` weights permuted among the chunk's visual voters (own generator) |
| `top` | the top 25% visual voters by salience vote 4, the other visual voters 0; text voters 1 (= ovo-172 `top`) |
| `rand25` (control for `top`) | a random 25% of visual voters vote 4, the rest 0 (own generator): same number of votes, no salience |
Plus question only (one read). The other-video read, Random, Newest only and DeltaS are in ovo-161 and are not repeated.
Salience is taken from the score attention the stream already computes (no causal mask, cache includes the new chunk), per store
layer and KV head; no extra forward pass.

## 3. Code and checks
- `experiments/ovo_bench/m173.py`: m161.py stream with a vote-weight option (weights as `m172.py`); archived scripts not edited.
- Smoke (shortest video): `base` bitwise equal to stream100; a `sal` stream with all weights forced to 1 bitwise equal to `base`;
  weights mean 1 for `sal`, `shuf`, `top`, `rand25` (|dev| < 1e-4); `sal` memory on that video equals the ovo-172-style replay of its logged weighted score (≥ 0.999 of drops).
  A failed check exits 3; the full run waits on afterok.
- Independent review of m173.py against m161.py / m172.py before the full run.
- Analysis `an173.py` with `experiments/tools/evalkit.py`: accuracy, paired differences with 95% video-level bootstrap CI, flips each
  way, per question type, longer half; numbers copied from its printed table.

## 4. Resources
≈ 46 GPU-h (from ovo-161 part 0: preparation 214 s, ≈ 375 s per stream, reads ≈ 400 s on an 8,396-chunk video; 5 streams ≈ 1.08 of
ovo-161's ≈ 43 GPU-h). A 4-stream version without `rand25` (≈ 38 GPU-h) would leave a `top` result open to "fewer voters". 32 parts, `--time` from ovo-161's measured part times; punim0478, partitions as ovo-161, QoS `publicgpu`
checked after submission (Slurm has put jobs on `publicgpu-xshort` three times). Runs after or alongside ovo-161; does not delay it.

## 5. Deliverables
Report `reports/173_<date>_salience_votes_9b.md`, ledger row, issue comment; records per AGENTS.md §4.

## Changes after the code review (2026-12-14, reviews/173_review.md)
- Smoke check "sal with all weights 1 = base" is token overlap >= 0.999 per stored layer plus equal answers, not bitwise: the weighted sum
  adds in another order (einsum) than the plain sum, so bitwise equality is not possible. The ovo-172 replay match is replaced by a check that
  the sal weights equal m172.py's formula; the shuf / top / rand25 weights are derived from the same normalised weights.
- The full run uses 40 parts on deeplearn (punim0478 fair-share is low), not 32.
- Bryan 2026-12-14: no delay for batching; the full run (36854191) uses the sequential mode, the smoke's batch speed is recorded only.
