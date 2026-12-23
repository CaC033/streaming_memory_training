# T010 — Is the evidence still in memory when the question is read? (analysis on T003 / T004 / T005 runs)

Status: **In progress by Bryan (with Claude): 2026-12-24: 2B part done (ovo-178: evidence kept ratio 1.07 vs random span); 9B part waits for ovo-161 (job A)**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Must** · Category (token life cycle): **LC6 question-time read**
Stage: **approved by Bryan 2026-12-05 ("just a quick analysis"); logging added to m161 / m162 / m163, analysis script written and
tested on synthetic files.** No experiment id of its own: it rides on ovo-161 (T003), ovo-162 (T004), ovo-163 (T005) and later on T009b.
Proposer: Bryan (with Claude). No GPU of its own.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** Better windows win because they keep more of the question's evidence in memory, more than a random span of the same length.
**Why run it.** Accuracy alone does not show the mechanism the paper claims.
**Expected.** Later-Use keeps evidence above chance (ratio > 1) and more than Random / Newest only; across streams, keeping more
evidence goes with more correct answers.
| Outcome | Meaning | Action |
|---|---|---|
| winner keeps more evidence, and kept evidence predicts correct answers | mechanism supported | §5.6 analysis paragraph and figure |
| similar evidence kept, different accuracy | the gain comes from elsewhere (which tokens of the evidence, or the DeltaNet state) | say so; the story changes from "keeps the evidence" to "keeps the useful part" |
| ratio ≈ 1 for every stream | no store targets evidence; evidence times may be too coarse | report as a limit; do not claim the mechanism |
No GPU; every outcome is a paper sentence.

## 1. Why (proposer's explanation)
The last stage of a token's life cycle is the question: only what is still in memory can be read. Accuracy alone does not say why
a first-impression window works. If a better X wins because it keeps more of the question's evidence (LVBench gives an evidence time
for each question), that is the mechanism the paper claims; if it wins without keeping more evidence, the story needs another
reason. The paper's open-items list already asks for it (§5.6 "Store logs: is the evidence span in the store at question time?").

## 2. Prior check
- ovo-149 / ovo-109 used the LVBench evidence times (`ev_a`, `ev_b`) for segment groups, not for stored KV entries.
- No run saved which tokens were stored at question time (the open item says to ask the collaborator; m161–m163 have not run, so
  they can save it now).

## 3. Hypothesis
Streams that answer more questions keep more of the question's evidence than a span of the same length elsewhere in the video,
and within a question, streams that keep more of its evidence answer it more often. Control: the same measures for a random span of
the same length in the same video (20 draws, shared by all streams), which separates "keeps this evidence" from "keeps that much of
the video anywhere" (Recent and Random differ in where, not how much, they keep). Tests: the mechanism behind the main claim.

## 4. What is saved (all three scripts)
`results/<run>/<video>.store.npz`, written before the video's `.jsonl` (so a finished video always has it): for every stream, per
full-attention layer, the chunk (= second) of every stored entry (KV head × entries), and the chunks of the recent window.
≈ 100 KB per stream per video. The prompt prefix is not included. Questions are read once at the end of the stream (current
protocol), so "question time" = end of stream for every question of a video.

## 5. Measures (`experiments/ovo_bench/an_evkept.py RESULTS_DIR`)
| Measure | Meaning |
|---|---|
| evidence kept (cov) | share of evidence seconds with ≥ 1 entry in memory, mean over store layer and KV head (recent window counts as kept) |
| entries per evidence second (tok) | stored entries from the evidence seconds per second; cov can saturate on long stores, tok does not |
| random span | both measures for a random span of the same length; ratio > 1 = evidence kept above chance |
| differences vs base | cov and 4-order accuracy, 95% video-level bootstrap |
| link to answers | per question, correlation across streams of cov with 4-order accuracy; accuracy change vs base split by kept more / same / less evidence |
Questions without evidence times are left out (2 videos have some, ovo-149).

## 6. Checks
- Smoke runs of m161 / m162 / m163 must write `<video>.store.npz`; each stream's stored counts per layer must equal the `old_per_layer`
  numbers in the `.jsonl` video row (one-line check in the report).
- The analysis was run on synthetic files (random stores give ratio 1.00, as expected).
- Code review of the added lines goes with the T003 / T004 / T005 reviews (AGENTS.md §4.4).

## 7. Resources
No GPU. Disk ≈ 100 KB × streams × videos (T004: 8 × 103 ≈ 80 MB).

## 8. Deliverables
One table per run (rows = streams) in that run's report, plus a short section for the paper (§5.6): whether the X that wins keeps
more evidence than the X that loses, with the random-span control.
