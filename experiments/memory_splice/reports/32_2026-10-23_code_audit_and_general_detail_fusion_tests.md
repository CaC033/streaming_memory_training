## Code audit and general/detail fusion tests (2026-10-23)

**Audit (diag_audit.py → results/diag_audit.json)**
- The key path (k_proj → k_norm → RoPE) recomputed from captured hidden states equals the model's cached keys: relative error 0 at all 8 full-attention layers. Our query function matches the model source (q_proj split into query and gate → q_norm → RoPE): error 0. Exact merge (two halves compressed and merged vs whole chunk): relative error 1.9e-7.
- BUG: in the 64-token checkpoints (QA-only and reconstruction), each learned query still has cosine 0.9998 with its tiled copies after training. A 64-token unit is effectively 16 tokens repeated 4 times. The "larger units do not help / capacity is not the bottleneck" result is therefore invalid.
- Overlap: the writer compresses the whole evicted chunk while the raw store keeps a subset of the same tokens.
- Answer-time attention share (last question token, averaged over heads):
  - Splices (64 memory + 512 raw): memory 2–21% per layer, mean ≈8.5%.
  - LVBench (64 memory + 4032 raw): memory 1–16%, mean ≈6%. Per token, a memory token gets ≈9× the attention of a raw token.
- Fixed-time units on LVBench (≈115 chunks): the first two units each cover about half the video; the last two hold only the most recent chunks.
- Train/eval differences noted: the training raw store is labelled by segment, the eval store by chunk. In training the memory is shown to later chunks; in the LVBench evals it is not.
- Run-to-run nondeterminism: the same condition (raw 4096, LVBench) in separate runs flips 4–6% of predictions, and accuracy differs by up to 0.013. Only within-run paired comparisons are reliable; cross-run differences under ≈0.015 are noise.

**Complementary vs overlapping fusion (lvb_comp.py / ev_comp.py, base-model stream, writers QA-only c6_time and reconstruction rec16)**
- Complementary means the general memory compresses only tokens that are not raw candidates; tokens the raw store later drops are folded back into their unit by exact merge.
- Without evidence details, for complementary fusion the evidence raw tokens are folded into their units.
- LVBench, total 4096:

  | Comparison | QA-only | Reconstruction |
  |---|---|---|
  | complementary minus overlapping | −0.004 [−0.012, +0.003] | +0.000 [−0.006, +0.006] |
  | memory + raw 4032 minus raw 4032 | −0.010 to −0.014 | −0.010 to −0.014 |

  About 13.8k tokens per video are folded back.
- Splices, total 576:
  - complementary minus overlapping: −0.001 / −0.002.
  - memory + raw 512 minus raw 576: −0.003 to +0.001.
  - Without evidence details, memory + raw 512 minus raw 576: +0.041 / +0.041 (complementary) and +0.041 / +0.044 (overlapping). All CIs exclude 0.
- Conclusion: the token overlap is a negligible fraction (raw keeps ≈4k of ≈100k tokens), so it is not the cause.

**Answer-time key gain and positions (lvb_gain.py, LVBench)**

Memory + raw 4032 minus raw 4032:

| Key gain | QA-only | Reconstruction |
|---|---|---|
| 0.5 | +0.003 [−0.004, +0.009] | +0.004 [−0.003, +0.011] |
| 0.75 | −0.003 | −0.003 |
| 1.0 | −0.017 | −0.017 |
| 1.25 | −0.034 | −0.039 |

- Unit token positions at the segment end, the segment middle, or spread over the segment: no difference (−0.022 to −0.013 at gain 1).
- The memory is too loud for the untrained reader. Turning it down only makes it neutral, never positive, when details are present.
