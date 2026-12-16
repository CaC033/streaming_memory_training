# Review of m161k.py + snaplib.py (ovo-161 end-of-video snapshots), 2026-12-16

Independent reviewer (a separate agent call; did not write the code). It read the diff against m161.py and, on the cluster, m90lib.qpass,
m38lib (lin_states / set_lin / kv_of / set_kv), memc.py (lm, CAP hook, fwd), transformers 5.5.4 cache_utils.py and
models/qwen3_5/modeling_qwen3_5.py. Nothing was run.

**Verdict: READY AFTER FIXES.** The snapshot logic is correct; the fixes concern how the snapshot-only path is checked. None changes an answer.

Correct:
- Snapshot is taken right after stream150, before stream100, any read, save_donor, set_bias; write_snap only copies to CPU.
- Contents cover everything the answer pass reads. The cache object only holds `layers`, `layer_class_to_replicate` and `offloading` (no
  seen-token counter). Full-attention layers: keys, values (prefix + stored + recent window), is_initialized. DeltaNet layers: conv_states,
  recurrent_states, has_previous_state, the is_*_initialized flags, max_batch_size, conv_kernel_size. Only dtype and device are skipped;
  they come from the 1-token forward and are the same (bf16, cuda). Positions are passed explicitly, so rope_deltas is not used.
- Rebuild: the 1-token forward of pq[:1] is the same call as the question-only cache; CAP, BIAS and TRN are off, so the attention wrappers
  pass straight through; layer classes match (asserted).
- qpass restores keys, values and DeltaNet states on every read, so snap_check leaves no state behind.
- No effect on answers: RNG is reseeded in every stream150 call; jsonl q rows, store.npz, donor and other.jsonl are unchanged.
- meta: opos = pos0[:, otok] is (3, NKV, n) as in save_donor; oscr and otok are aligned; mp, spans, lay, rtok are correct.
- Part assignment is unchanged.

Must fix:
1. The snapshot-only path (snaponly) was not gated and not smoke-tested: a read-back mismatch was only recorded, done.json was still
   written and resume would skip the video for good.

Should fix:
2. snaponly used the full question list while the stored jsonl may hold fewer (smoke): KeyError.
3. Preemption between the jsonl and done.json made resume re-stream the whole video in snaponly.
4. snap_eq was put in vrow['smoke'], which then became non-empty for every video.
5. Disk: ~130 GB against 301 GB free on punim0478.
6. Compute: re-streaming the 24 done videos; no m161.py job may still write to results/r161/lvb.
7. lay / st of the last stream stay on the GPU until the next video in snaponly (harmless).

## Fixes (2026-12-16, before any run)
1. A read-back mismatch now ends the job (exit 3) before any output, in one() and in snaponly(). The smoke also runs snaponly() on the
   smoke video in the same job: re-streamed answers must equal the jsonl bit for bit and every snapshot must read back exactly.
2. snaponly() uses only the questions present in the jsonl.
3. done.json is written before the jsonl, so a preempted job redoes one(v), never snaponly(v).
4. Snapshot checks go to vrow['snap_eq']; vrow['smoke'] is filled for the check video only, as before (it carries snap_eq there).
5. Accepted by Bryan (2026-12-16).
6. Accepted by Bryan (about +25-30 GPU-h); all m161.py jobs were cancelled while still pending before m161k was submitted.
7. Fixed (del S, lay, st).
