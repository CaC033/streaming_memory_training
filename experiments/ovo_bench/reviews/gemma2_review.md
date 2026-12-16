# gemma-2 code review (2026-12-17)

Reviewer: a separate agent call that did not write the code (read-only; no GPU, no torch on its machine: diff of gemma1.py -> gemma2.py, comparison
with m155.py `age` and m157.py `sharedall`, `py_compile`, and a pure-Python mock of the deferral logic, 14 scenarios).
Reviewed file: first build of `gemma2.py` (md5 dc6f11c1...). **Verdict: READY AFTER FIXES** (no must-fix, four should-fix). Fixed file: md5 c989ea1b...

No issue found in: the `ours` / `rand` / `recent` / `full` / `native32` paths (same operations in the same order as gemma1.py; the pre-hook returns
None when nothing is hidden); the `age` rule (store columns, head grouping, sum over reader layers, age = k - arrival frame + 1 as m155 line 92);
the `shared` rule (summed before the trim, in `ctok` column order, as m157 lines 92-95); the hidden columns and the layers the hook touches.

| # | Finding | Fix (before any run) |
|---|---|---|
| 1 | `flush_pend` popped the kept cache before the deferred other-video read; an OOM there left the first video unwritten and crashed the next flush | pop only after the read; an OOM in the deferred read writes the video without `ours.other` |
| 2 | the first video was written only after all streams of the second; a preempted job lost it on every resume | `flush_pend()` right after the donor is updated |
| 3 | the self-donor check cannot see a wrong slice or a broken restore | a donor that differs (own store reversed in time, half length): tensors in the store slots equal the donor, everything outside unchanged, exact restore |
| 4 | hidden-vs-removed letter gap with a 0.5 limit could stop a job spuriously and has little power | exact check instead: attention from the question to the store columns is 0 in the hidden reader layers and > 0 in the others, for every hide set; letter gaps recorded only |
| 5 | `shared`: the cross-layer assert missed the last eviction | assert once more at the end of the stream |

Notes kept for the report (not code errors):
- `ours.other`: cached keys carry the donor's positions; a longer donor puts stored entries after the question's position, so "other < own" mixes
  content with a position mismatch. Compare `other` with `hall` (no store at all) too; the donor's length is recorded (`donor_nF`).
- `shared`: layer 23's score sums 4 reader layers (23/29/35/41), so it carries about 4/7 of the shared ranking; on Qwen every layer has one reader.
- A job that processes a single video writes it with `donor = None` and no `ours.other` reads: filter on `donor` in the analysis.
- The age / shared rankings are exercised only by the small-budget streams of the check (no reference to compare with); their logic was read against m155 / m157.
