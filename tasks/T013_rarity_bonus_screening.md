# T013 — Exploratory: does a small part of the video take over the store? (rarity bonus, screen first)

Status: **Incomplete (on hold, Bryan 2026-12-24): screen done (ovo-178): crowding median 0.40007 [0.393, 0.409], on the 0.40 threshold, not measurable; rarity bonus not built**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **Medium (step 2: Hold, LC4 blocked at level 1)** · Category (token life cycle): **LC4 ranking at the cut-off**
Stage: **exploratory, approved by Bryan 2026-12-05.** Step 1 = screen on the T010 store logs (`an_evkept.py`, "T013 crowding"),
tested on synthetic files. Step 2 (a bonus for rare moments) only if the rule below says so. Group: LC4 ranking at the cut-off.
Proposer: Bryan (with Claude), after reading PR #1 (band rerank).


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** A few moments (long static scenes) take a large share of the store, and questions about other moments lose their evidence.
**Why run it.** The score sees attention, not how much of one scene is already stored; this would be a structural gap in the ranking.
**Expected.** Some crowding in long static videos; unclear whether it costs answers.
| Outcome | Meaning | Action |
|---|---|---|
| busiest 10% of seconds hold ≥ 40%, and wrong answers keep less evidence | crowding costs answers | step 2 rarity bonus (~5.5 GPU-h), after the cut-off-ranking prior check is argued |
| crowding but no link to wrong answers | crowding is harmless (repeated content is cheap to lose) | no step 2; one analysis sentence |
| no crowding | nothing to fix | no step 2 |
Step 2 sits in a direction blocked at level 1 (seven earlier ranking changes failed); it must be argued as a structural change.

## 1. Why
The later-use score rewards attention, and cannot see that the store already holds hundreds of tokens of the same scene. A long static
scene could take over the store while short, one-off moments keep nothing. The PR's band rerank cannot fix this: it only reorders near
ties in the middle of the ranking, which are rarely at risk.

## 2. Step 1 (no GPU): screen on T004 / T003 runs
Per stream: share of stored entries held by the busiest 10% of seconds in memory; entries per evidence second for questions answered
right vs wrong (4-order mean ≥ 0.5 vs < 0.5).
**Rule (fixed before the run):** build step 2 only if, for the current method, the busiest 10% of seconds hold ≥ 40% of the store
and wrong answers keep fewer evidence entries than right ones.

## 3. Step 2 (only if step 1 passes)
At each selection, rank by u / (1 + λ · c), c = entries already stored from the same moment (same 10-s span; variant: number of stored
keys with cosine > 0.9, linked to the T009 copy measure); λ fixed in advance from step 1 numbers, not tuned on accuracy. Control: the
same bonus with "moments" assigned at random (same sizes). Extra stream in a later 2B LVBench job, ≈ 5.5 GPU-h.

## 4. Prior check (must be done before step 2)
With `check_loop.py --groups`, the group "LC4 ranking at the cut-off" is BLOCKED at level 1 (7 failed attempts in a row: ms-54, ovo-03,
ovo-06, ovo-07, ovo-46, ovo-47, ovo-50, all 9B, before November). Step 2 therefore has to be argued as a level-2 change (the store's
make-up across time, not one component), or the old LC4 line has to be closed in `closed.md` first. Both need the humans.

## 5. Related
DeltaS forces coverage with 4 equal time spans (ovo-156: DSours, its score in our layout, below Later-Use Memory, but score and spans
changed together). PR #1 `temporal_cov` reserves 25% of slots for even coverage (no result reported).
