# T005 — 9B window confirmation (full LVBench)

Status: **Deleted 2026-12-24 (Bryan): own-frame scoring is already the shortest later-use range (one 1-s chunk = one merged frame); all ranges tie on 2B (ovo-162); a 9B check would need the full sweep**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **LC3 first-impression window**
Stage: **approved by Bryan 2026-12-04, conditional on T004 (ovo-162).** Experiment id: **ovo-163**. Proposer: Bryan (with Claude).
Evaluation only, no training.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** The window ordering found on 2B holds on 9B.
**Why run it.** DeltaS reports 9B; a 2B-only window result could be a small-model effect (on 2B, keeping everything is worse than a
bounded store, ovo-115).
**Run only if** T004 / T009b give a winner different from the current window with an interval that excludes 0. If the current window
wins or ties, there is nothing to carry over: T003 already gives the 9B current-window row, and this ticket is deleted (saves ~40 GPU-h).
**Expected.** Same order as 2B, smaller gaps (9B reads its memory better).
| Outcome | Meaning | Action |
|---|---|---|
| winner ≥ current on 9B, own chunk lower | window result holds across sizes | main X of the paper |
| winner < current on 9B | the best window depends on model size | report both; the paper keeps the current window as default |

## 1. Why
DeltaS reports Qwen3.5-9B, and the paper compares with its published 9B numbers. The window claim must hold on 9B, not only on 2B, where
keeping everything does worse than a bounded store (ovo-103/115) and a short-window win could be read as a small-model effect.

## 2. Prior check
- T004 / ovo-162 (2B sweep) decides the "best window" row. If T004's curve is flat, re-discuss T005 before running.
- ovo-06 (9B, older store): divide by age −9.0, 300-s half-life −2.3. ovo-70: 9B Later-Use Memory 874 / 1,549.
- `check_loop.py` output: to paste here before submitting.

## 3. Hypothesis
The ordering found on 2B holds on 9B: the best window from T004 / T009b ≥ current Later-Use Memory > scoring on arrival.
All rows paired in one job (same layout, size, seed). Content control on 9B comes from T003.

## 4. Settings
Qwen3.5-9B, Later-Use Memory layout (layers 3/7/11/15 at 2x, 19/23/27/31 prefix + recent window), M = 8,192, full LVBench 1,549 q.
Streams: `base`, `arrival`, the winner(s) of T004 / T009b (definitions as T004; running sum dropped 2026-12-05).

## 5. Code
`experiments/ovo_bench/m163.py` (= `m162.py` + `--vars`, other-video read off), `m163s.slurm`, `m163.slurm` (32 parts, 3.5 h).
Submit with `sbatch --export=ALL,VARS=base,arrival,<winners from T004 / T009b> m163.slurm` (2026-12-05: running sum dropped; the
window-mask smoke check now runs its own two streams on the first video) after `mkdir -p results/r163/logs`.

## 6. Checks
Smoke `CHECK`: `stream150_base_eq_stream100`, `C_zero_bias_eq_base` 3/3, `w_inf_eq_sum`. `base` near ovo-161 base (same model, layout).

## 7. Resources
About 9.9 GPU-h per stream (ovo-66b rate) × 4 ≈ **40 GPU-h**. Approved by Bryan 2026-12-04.

## 8. Deliverables
Report `reports/163_<date>_window_confirm_9b.md`, ledger row; paired table as T004; paper §5.2 9B column.
