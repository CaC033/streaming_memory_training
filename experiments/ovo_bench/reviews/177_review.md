# Review 177 (m175.py, mk_m177.py / m177.py, an177.py) — independent, read-only

**Verdict: READY AFTER FIXES** (m175 and m177 are ready as code; an177 needs two small fixes before its numbers are used).

What I checked: `md5(ref_m174.py) = e23fe479…` (matches); `python3 mk_m177.py ref_m174.py X` reproduces `m177.py` byte for byte; full diffs ref→m175 and ref→m177; `stream150` of ref_m174 vs m161 (identical except one comment line); `m100lib.stream100`; an177 line by line.

## 1. m175.py
Diff vs ref_m174 = docstring (3 lines prepended) + line 431 `<= 0.5` → `<= 1.0`. Nothing else changes outputs. Mixing is sound:
- Video assignment depends only on `VSEL`, `need`, `--nparts`, `--part` (lines 100–103, unchanged) → same 7 videos with `--vset all --nparts 16 --part 1`. Seeds are per video (`SIDX[v]`), not per part.
- The failed job exited at line 433 (`sys.exit(3)`) **before** any `.jsonl/.npz` write (lines 435+), so part 1 has no partial outputs to collide with; the resume test (`os.path.exists(jsonl)`) is safe whichever outdir is used.
- Every comparison an177 makes (read X − plain) is within one job and one cache per video, so a different job/GPU for part 1 does not bias the gains.

Must pass explicitly: `--vset all --nparts 16 --part 1 --outdir <…>` (defaults are `sub20` and `results/r174/lvb20`). The `--maxdiff` provenance is not in the jsonl; note the m175 job id in the report.

## 2. m177.py
(a) **Same as m161 Brand.** `stream150` body is identical to m161's; `torch.manual_seed(seed)` (seeds CPU and all CUDA generators) is the first statement; the draw order is one `torch.rand(NKV, nf)` per full-attention layer per chunk (line 174, incl. FACL-0 layers and nf = 0), same as m161. Nothing between seed and draws differs (prefix `fwd`, chunk `fwd`, `att_`; any RNG use inside `fwd` would be identical in both scripts anyway). Capacities (`capj`) do not depend on the score, so the stored token set is a deterministic function of the seed. Layout comes from `FBASE = m100lib.FACL` → depends on env `M100_FAC`; the m177 slurm must set the same env as m161/m174 (best: copy m174.slurm, change only script/outdir/flags).

(b) **Repeat check is valid.** The hook only slices `cache.layers[li].keys` into `TAB` (no RNG, no write to cache); calling it after the budget assert instead of before `btot` (as in stream100) changes nothing. `stream150_base_eq_stream100` still exists (line 376) and for rand compares main vs repeat keys/values bitwise — meaningful as a determinism check, plus `repeat_otok_eq` and `stored_col_is_otok` (main cache columns vs keys recorded in the repeat). The key name is now misleading; `SM['stream_ref']='repeat'` documents it.

(c) **Reads behave identically.** `oscr` is used only by `set_bias(..., zero=True)` (shape only) and the new `rand_scores_in_01`. Timelines, `set_bias_tl`, judge layers (`nold`), `cr`/`cr_scale` use only `otok`, `t2c`, counts; counts per layer equal the score store's, so `cr_scale` and budget are identical per video. The `other` control uses the same-video sub timeline built on the Random store — correct control for that store.

(d) **`--ret score` = m174 in outputs.** `lg`, `meta`, `.tl.npz`, `.store.npz` are unchanged; the jsonl video row gains `ret`, `maxdiff`, `smoke.stream_ref`; `pass` can differ only if maxdiff ∈ (0.5, 1.0]. Compare `lg` fields only, with the same `--vset`/`--smoke N` as the archived smoke. Bitwise equality across jobs needs the same GPU type; if the archived smoke ran on another type, run m174 and m177 `--ret score` in one job.

(e) No extra cost vs m174: the repeat replaces m174's `stream100` call; peak memory = two caches on the first video, as in m174.

## 3. an177.py
Statistics are right: video-level bootstrap, ratio of sums (`s[IDX].sum(1)/c[IDX].sum(1)`), same resamples for all statistics, paired by question. Mean-of-4 rule `(gt - k) % n` matches `rot()` (`options[k:]+options[:k]`, `gt=(gt-k)%4`); `n = len(lg) = 4`.

### Must-fix
1. **an177.py:20 does not fail on mismatched question sets**: `ids = sorted(set(QO) & set(QR)); assert ids` silently drops questions missing from one folder (e.g. part 1 not yet merged, a crashed job). Replace with `assert set(QO) == set(QR), (len(QO), len(QR), sorted(set(QO) ^ set(QR))[:10])` and, for the full run, `assert len(ids) == 1549`.
2. **an177.py:24 prints instead of checking the store type**: assert `{v.get('ret') for v in VR.values()} == {'rand'}` and `all('ret' not in v or v['ret']=='score' for v in VO.values())`. A run with `--ret score` by mistake would otherwise give gain(ours) − gain(random) ≈ 0 and verdict "generic read". Also assert budget match per video: `VO[v]['old_per_layer'] == VR[v]['old_per_layer'] and VO[v]['cr_scale'] == VR[v]['cr_scale']`.

### Should-fix
3. **Zero-GPU proof of (a)**: compare `results/r177/…/<v>.store.npz['L{li}']` with `results/r161/lvb/<v>.store.npz['Brand__L{li}']` for all 103 videos (chunk ids must be equal). Add it to an177 or run once; also print m177 plain vs r161 `Brand@o*` accuracy (should agree within ~1 point).
4. **an177.py:47 verdict when G1 and G2 both hold**: it prints "tied to the Later-Use store", but the read then also helps the Random store, so by AGENTS §8 ("tricks any baseline could copy are not contributions") the honest text is "helps any store, more on ours (+x [CI])". Split that case.
5. **an177.py:45 rules use `raw`**: ovo-174's idea under test was `sub` (the subtraction). Confirm `raw` is the read the paper would add; otherwise apply G1/G2 to that read (keep rules fixed before the run).
6. **m177.py:96 default `--vset sub20`** with default outdir `results/r177/lvb_full`: an easy wrong run. Pass `--vset all` in the slurm (or change the default via mk_m177).

### Nits
- an177.py:24 smoke "pass" is always True by construction (failed jobs exit before writing); also print our folder's smoke status (m174 vs m175 parts).
- m175.py:36 usage line still says `m174.py`.
- m177 `stream150_base_eq_stream100` key name for rand (documented by `stream_ref`).
- an177 docstring says ours = `results/r175/lvb_full`; make sure that one folder holds all 103 videos (96 from m174 + 7 from m175), or have it take the m174 folder plus the m175 folder.
