# Review of ovo-172 / T017 code (m172.py, m172*.slurm, an172.py), 2026-12-13

Independent reviewer, read-only. Compared against m166.py, m166*.slurm, an170.py, an169.py and the T017 ticket.

## m172.py: stream and logging (checks a-i)
These are correct; no change is needed:
- (a) The stream is unchanged. `diff` against m166.py touches only the logging. The cache, otok, oscr, ruse, rtok, rchk, budgets and `queries_sel` are identical.
- (b) Nothing draws from the global RNG. The shuffle uses a separate CPU `Generator`, `R` is a clone, and `Ai` and `s` are copies.
- (c) The layout assert follows from line 113 (`N_ == P + no + len(rtok)`).
- (d) The diagonal mask is right: `sel` is chunk-local.
- (e) `view(NKV, G, ...)` matches `repeat_interleave`.
- (f) The weights match the ticket.
- (g) UW is added for the same tokens and chunks as `ruse`.
- (i) Outputs are written with `.tmp` + `os.replace`.

Findings:
1. **m172.py:152 (should-fix).** Resuming hides failed checks. A video whose CHECK failed is still saved (lines 168-172). On the next run (requeue, or a rerun into `r172_smoke` after a code fix) line 152 skips it, so no check runs and the script prints `ALL_DONE172` with exit 0. Example: the smoke fails, the code is fixed, the smoke is resubmitted, and it passes without testing anything. Fix: on skip, read `{v}.json['smoke']['pass']` and set FAIL. Or do not save on a failed check. Or delete `r172_smoke` before resubmitting.
2. **m172.py:82 (note).** The docstring says the seed is `172*100003 + chunk`; the code uses `+ k*7 + h_`. If NKV is 8 or more, the seeds of (k, h=7) and (k+1, h=0) collide. The seed also does not depend on the layer. This is harmless for a control but should be documented correctly.

## Slurm files
3. **m172.slurm / m172s.slurm (note).** Both pass the exit code on correctly. The array is 0-9 with `--nparts 10`, as in m166. The defaults are still punim2888 (`-A`, `-o`). The ticket runs under punim0478, so `sbatch -A ... -p ... -o ...` and `SMT_ROOT`/`MEMC_MODEL`/`SMT_PY` must be overridden, as for T009. Exit 3 does not requeue, which is the intended behaviour.

## an172.py
The index spaces are right everywhere:
- `mem` holds indices into `t`; `keep` holds absolute token ids.
- `att`, `kp`, `ts`, `e` and `sal` are in the `cand` space.

These are also correct:
- `replay_end` and `spread` are byte-identical to an170.
- The cap comes from the r172 DROP log.
- AUROC uses average ranks, so ties are handled.
- The life mask in a_young covers ages 1..life.
- b_cell is causal: it only uses tokens that left the window at earlier chunks, and text tokens get the text mean.
- The bootstrap resamples videos.
- The rule thresholds match T017 section 4.

Findings:
4. **an172.py:111-113 (should-fix before step 0 is read).** Raw salience is confounded with time and cache size. `att_` is a softmax over all cached keys. In the early chunks, before the cache reaches MBUD, there are fewer keys, so in-chunk attention mass, and with it salience, is larger. The salience of whole chunks also varies with the scene. The voter weights in m172 are normalized per chunk, but step 0 ranks raw `SAL` across the whole video. The position-only baseline (`cmean[cc]`) has no time component. So "salience − cell average" can come out above 0 because question reads lean towards early seconds, or because whole chunks differ, not because of within-chunk content. Short videos, which spend most of their stream filling the cache, make this worse. Fix: rank `sal / mean(visual sal of the same chunk)`, using `arr[cand]` as the group. That is the quantity the weights actually use.
5. **an172.py:125-130 (should-fix).** "Evidence seconds kept" is not the an169 measure. an169 clips the seconds to `[0, nC)` and leaves out the seconds still in the recent window. an172 counts recent-window seconds as kept for every rule and counts seconds ≥ nC as never kept. Both dilute the differences, so the "> 0.05 drop" flag fires less often than on the ovo-169 scale. Fix: `secs = arange(max(es0,0), min(es1,nC))`, drop the recent seconds (`inrec`), and skip the question if nothing is left.
6. **an172.py:140-176 (should-fix).** The decisions are not gated on the checks. When `okr` fails, the script prints "nothing below is decided" but still prints and saves `dec` labels such as "candidate". The script also never reads the m172 meta check (`smoke.pass`, `UW_one_eq_U_maxrel`, `weight_mean_dev`), and `drop_eq_r166` is printed only. a_young uses the r166 A, and r166 may have run on another GPU type (the partitions mix A100, H100 and L40S, which are not bitwise equal). Fix: require `okr`, every `meta['smoke']['pass']`, and `drop_eq_r166 ≥ 0.999` before labelling, and set `dec='not decided'` otherwise.
7. **an172.py:131 (note).** If a video has no question with `tot > 0`, `np.mean([], axis=0)` returns a scalar NaN and `[*...]` raises. This is unlikely, but the script would crash after a long run.
8. **an172.py:112 (note).** `cmean` is computed over the whole video, including future chunks. That is acceptable for an offline position baseline, but the report should not call it causal. The causal version is the m172 `e_cell`.

## Verdict
READY AFTER FIXES. m172.py and the slurm files can go to the GPU now if finding 1 is handled by hand (empty `r172_smoke` before each smoke). Fix findings 4-6 in an172.py before its output is read.
