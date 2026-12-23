# T011 — How much of the memory does a question use? (Rena's coverage bound, on the memory that survives to the question)

Status: **Incomplete (on hold until after the paper deadline, Bryan 2026-12-24): step 1 capture done in ovo-162 (.qatt.npz, 103 videos); analysis needs no GPU**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Medium (step 2: Hold)** · Category (token life cycle): **LC6 question-time read**
Stage: **step 1 approved by Bryan 2026-12-05 (analysis first); capture added to m162 (T004), analysis script written and tested on
synthetic files.** Step 2 (a question-time method) only if the rule in §5 says so. No experiment id of its own: rides on ovo-162 (T004).
Proposer: Bryan (with Claude), from Rena's note `kv-bound` (dev, commit 5c49079, 2026-12-03) and the meeting note "Rena's code is
about dynamic usage of cached memory, can try for QA inference".


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** At question time, attention concentrates on a small part of the stored memory, and more on the evidence than on a random span.
**Why run it.** Rena's coverage bound suggests reading only the covering windows could remove distraction (step 2).
**Prior evidence against step 2.** A read-time bias by score lost 55 questions (ovo-150): reshaping the read has hurt before.
**Expected.** Concentrated (attention is sparse: REFOCUS finds ~82% of entries below half an even share), but much of it on the prompt
prefix and recent window rather than evidence.
| Outcome | Meaning | Action |
|---|---|---|
| concentrated and on the evidence | covering windows find the answer | step 2 (~3 GPU-h, with random-window control) |
| concentrated, not on the evidence (prefix / recent window) | a read-only-covering step would drop the evidence | no step 2; report the bound as an analysis |
| spread | no small covering set | no step 2 |
Step 1 is free; step 2 runs only in the first case.

## 1. Rena's note in short
KV memory at time t lies between a lower bound, the smallest set of past windows that answers the current question within an error ε,
and an upper bound, every token seen so far. A computable version of the lower bound: rank windows by the question's attention and
count the fewest windows that cover 1 − δ of it, k(δ). The note says itself that the lower bound needs the question, so it is an ideal
for "video first, question later", not a storage rule.

## 2. Change agreed with Bryan (fixed memory)
We never hold the full history at question time, so the bound is measured **only over the memory that survived to the question**
(prompt prefix + store + recent window, 8,192 entries per full-attention layer). Windows = 1-s chunks of that memory. This keeps
the fixed memory size and the streaming rule (after the question only what is stored is read).

## 3. Hypothesis
Questions put most of their attention on a small part of the surviving memory, and more of it on their evidence seconds than on a
random span of the same length. Control: random span of the same length in the same video (20 draws). Tests: whether a question-time
step that reads only the covering windows could help (step 2), and, with T010, how the store relates to answers.

## 4. What is captured (`m162.py`, base stream, original option order; no extra forward pass)
During the base stream's normal read, a read-only hook in the attention function sums each full-attention layer's attention from all
question tokens and query heads onto each cache column, then per second of memory. Saved per question: attention per second
(layers × seconds), and attention on the prompt prefix, on the question tokens, and in total. File `<video>.qatt.npz` (≈ 1–2 MB per
video). Smoke check `qcap_read_eq`: the read with the hook gives the same letter scores as without it (all smoke questions).

## 5. Measures and rule (`experiments/ovo_bench/an_qatt.py RESULTS_DIR`)
Per layer and summed over the store layers: share of attention on video entries vs prompt prefix; k(0.5), k(0.2), k(0.1) in seconds,
as a share of seconds in memory and of entries in memory; evidence share vs random span (ratio); whether the k(0.1) seconds include an
evidence second; split by correct / wrong answer.

**Rule for step 2 (fixed before the run):** if k(0.1) covers ≤ 25% of the entries in memory (median over questions, store layers),
questions concentrate on a few windows, and step 2 is worth a test: the question reads only the windows covering 1 − δ of its
attention (others hidden), δ ∈ {0.1, 0.2} fixed in advance, with a control that keeps the same number of random windows; extra reads
inside a later job, ≈ 2–3 GPU-h. Otherwise step 2 is not built.

## 6. Limits
- Attention is only one way the memory is used; the 18 Gated DeltaNet layers also carry the whole video in their state.
- All questions of a video are read at the end of the stream (current protocol).
- One read (original order) on the base stream only; other streams can be added by extending `QCAP_STREAMS` in `m162.py`.

## 7. Resources
No extra GPU (the hook runs inside existing reads; a small extra softmax per layer and question). Disk ≈ 0.2 GB for T004.
