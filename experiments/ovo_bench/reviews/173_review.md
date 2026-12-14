# Review of ovo-173 / T018 code (m173.py, m173.slurm, m173s.slurm), 2026-12-14

Independent reviewer (read-only; did not write the code). Compared against m161.py `stream150(ret='score')`, m100lib.stream100,
memc3.queries, memc.gdn_forward / CAP hook, m90lib (att_, qpass, attn90), m38lib (lin_states, kv_of / set_kv, hooks), m172.py and the
T018 ticket. Also checked the transformers 5.x cache classes (`DynamicLayer`, `LinearAttentionLayer`) and `Qwen3_5TextModel.forward`
from a local install (the Spartan version may differ slightly). No GPU code run; `ast.parse` and `bash -n` pass.

## Findings

1. **BLOCKER. m173.py:178 (`agree`) returns 0 whenever a layer has no stored tokens, so the smoke always fails.**
   `otok` holds all 8 full-attention layers. In the B1 layout (FBASE = [2,2,2,2,0,0,0,0]) layers 19/23/27/31 keep 0 old tokens, so
   `len(intersect) / max(0, 1) = 0` and `min(...)` over layers gives 0.0. As a result `sal_one_tokens_vs_base = 0`, `SM['pass']` is
   always False (exit 3, the full run never starts), and `batch_tokens_vs_seq_min = 0`, so `BATCH_OK` is always False.
   Fix: compare only layers where either side has tokens, e.g.
   `zip(...)` filtered by `if a_.shape[1] or b_.shape[1]`, or loop over `j` with `FBASE[j] > 0`. Return 1.0 when no layer qualifies.

2. **SHOULD-FIX. A smoke check from the ticket is missing (T018 §3).** The ticket asks that "`sal` memory on that video equals the
   ovo-172-style replay of its logged weighted score (≥ 0.999 of drops)". m173 does not do this. It also replaces "a `sal` stream with all
   weights forced to 1 bitwise equal to `base`" with `sal_one`: ≥ 0.999 token overlap plus equal answers. That replacement is the
   right call, because the einsum and `.sum(1).view().sum(1)` add in different orders and so cannot be bitwise equal. But it is a
   deviation from the ticket. The `sal_one` check tests the weighted-sum path. It does not test that the `sal` / `top` weights match
   m172. Fix: either (a) record both deviations in the ticket before the run, or (b) add a cheap check in the smoke. For example, on
   the first few chunks of the seq `sal` / `top` / `shuf` streams, recompute the weights with a verbatim copy of m172.py:79-83 (seed
   172 swapped for 173) and assert they are equal.

3. **SHOULD-FIX. m173.py:197-203: an error in the batch part of the smoke blocks the sequential full run.** The batch comparison runs
   after the seq checks and is not guarded. An exception there (OOM, the `widen` assert on an unexpected tensor attribute, an fla
   kernel problem at B=5) gives a nonzero exit even when every seq check passed. Because the full run waits on `afterok`, it would
   not start. Fix: wrap lines 197-203 in `try/except Exception as e:` and set `SM['BATCH_OK'] = False` and `SM['batch_error'] = repr(e)`.
   Then the exit code depends only on the seq checks, as the docstring says.

4. **NOTE. Seq path vs stream100 (question 1): verified, bitwise equality is reachable.**
   - The `torch.manual_seed(seed)` happens before the prefix forward.
   - The chunk forward is the same as `fwd`. `e.expand(1,..)` and `pos.expand(-1,1,-1)` are the same views.
   - `memc._pre` stays off (CAP['on'] is False). CAPB keeps the whole tensor, and `hb[0]` equals `kwargs['hidden_states'][0]`.
   - There is one `torch.randperm(L, device=DEV)[:128]` per (chunk, store layer) in FULL order, skipped for FACL 0, the same as
     memc3.queries. `qrows` is memc3.queries line for line.
   - `att_` on `keys[0:1]` gets the same tensor.
   - The `base` vote expression is identical.
   - carve = (0 + nstore - 1) // nstore = 0, the same as stream100 with nsec = 0.
   - Eviction and gather are the same.
   - The weights for shuf and rand25 use CPU `Generator`s and never touch the global RNG.
   - For B=1, `widen` is a no-op: `.contiguous()` returns the same tensor.

5. **NOTE. Batching (question 2): no correctness problem found.**
   - Cache layer tensors are `keys`/`values` (B, NKV, N, D) and `conv_states` / `recurrent_states` (B, ...). All are batch-first.
     The `widen` assert fails loudly if some other tensor is not.
   - `gdn_forward` is written for a general B (reshape (B, L, ...), conv1d over (B, C, L+Kc-1), fla initial_state (B, H, K, V)).
   - Position ids are 3-row, so `text_position_ids = None`. Flash-attention packed-sequence detection is therefore off for both
     B=1 and B=5. No attention mask is built, so each item is causal bottom-right on its own.
   - Equal cache length per layer across streams holds by construction: `capj` and `no` do not depend on scores. Line 142 asserts
     it for every stream.
   - `slice_cache` is safe for `qpass`. `update_recurrent_state` does an in-place `copy_` into the layer tensor, but slice_cache has
     cloned it. Full-attention updates reassign the attribute on the shallow-copied layer. `qpass` restores the slice, not the batch.
   - `max_batch_size` stays 1 on widened linear layers. It is unused in the forward.
   - Batch and seq will not be bitwise equal (GEMM shapes differ). Within one mode, all 5 streams share the same numerics, so the
     paired comparison stays fair.

6. **NOTE. Weights (question 3): match m172.**
   - `sal`: normalise by the mean, cap 5, rescale to mean 1.
   - `top`: weight nv/ntop on the topk.
   - `shuf`: `ws.gather(perm)`.
   - The diagonal mask `R[:, arange(nq), sel] = 0` is correct.
   - `salK` uses `view(NKV, G, L)`, which matches `repeat_interleave`.
   - The einsum `'kgqn,kq->kn'` has the right shapes.
   - `vrow = vis_tok[sel]` indexes the sampled rows, the same as m172's `cell[a+sel] >= 0`. `W[:, vrow]` lines up with it.
   - Seeds `7*k + h` collide across chunks only if NKV ≥ 7. The seed does not depend on the layer, as in m172 (documented).

7. **NOTE. The strict equal-answers check could flake.** `sal_one_answers_eq_base` requires all answers to match. Summation-order
   noise can flip a near-tied topk, which changes a few tokens and could in rare cases change an answer. If this check alone fails
   while token overlap is ≥ 0.999, look at the case before treating it as a bug.

8. **NOTE. The BATCH_OK speed rule.**
   - Reads (4 orders × questions × 5 streams) run one stream at a time in both modes. Reads are a large share of the time (ovo-161:
     ≈ 400 s of reads vs ≈ 375 s per stream on the longest video), so 1.5x may be hard to reach even if batching the stream helps.
   - Seq is timed first, with B=1 kernels already warm from the prefix and Q reads. B=5 may need one triton autotune pass.
   - Both effects are small or conservative. The rule is meaningful as written. Report the stream-only times too if you can.

9. **NOTE. Slurm.**
   - Exit codes pass through correctly (`rc=$?; exit $rc`, with `os._exit(3)` on a failed check). The skip on an existing smoke
     output sets FAIL. Resume uses one jsonl per video with `.tmp` + `os.replace`.
   - The array is 0-39 with `--nparts 40`; the ticket says 32 parts. The defaults use `-A punim2888`; the ticket says punim0478.
     Override both at `sbatch`.
   - Preempt partitions cancel jobs after about 1 h 06 min and do not requeue (docs/spartan.md). The longest videos (prep + 5 streams
     + reads, likely more than an hour in seq mode) can never finish there. Resubmit leftover parts with non-preempt partitions only.
   - `--time=04:00:00` is within the gpu-a100-short maximum.

10. **NOTE. The full run checks nothing.** `weight_mean_dev` is recorded but not enforced. Consider failing a video (or at least
    printing a WARN) if `wdev > 1e-4`, so a NaN in the weights cannot pass silently. One possible cause: a chunk whose visual
    salience is all 0 gives 0/0 in `ws / ws.mean`.

Verdict: READY AFTER FIXES (finding 1 required; findings 2 and 3 recommended before the smoke).
