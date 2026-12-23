# Review of gemma3r.py (gemma-3), condensed

Independent reviewer (separate agent, did not write the code), 2026-12-23, by reading plus numpy checks; no GPU and no torch in the review.
**Verdict: READY AFTER FIXES.** With default flags no crash, formula or state bug found. gemma3r.py rebuilds byte-identical from mk_gemma3r.py.

| # | Finding | Fix (all applied before any run) |
|---|---|---|
| must 1 | `--extra 1` wrote another video's store under the key of the `other` control | key is now `ours.othervid` |
| must 2 | an OOM inside checks_read left later videos unchecked | the first-video flag is cleared only after both checks pass |
| must 3 | analysis: "larger gain on our store" could print when only the Random store lost | needs G0 and G2; separate sentence for G2 only |
| should 4 | no check would catch wrong seconds of the stored entries | `ochk_ok`: token position -> second for every layer, keys = the full stream's keys in layer 5 |
| should 5 | missing videos ended with exit 0 | exit code 4 with the list (3 until 2026-12-23; changed so that 3 = failed check, as in the GPU handoff) |
| should 6 | 13 LVBench questions have the evidence end before the start | left out of the evidence table |
| should 7 | job file: QoS line, log folder, other clusters | added / explained in the hand-over steps (GPU handoff, Job E) |
| should 8 | analysis crashed when a layer had no evidence value | skipped |
| nits | uniform check ungated; one-question videos out of `sub - other`; bias range printed; one outdir per setting; rules use `raw`, PR #14 as shipped is `sub_ts` | applied / noted in the hand-over steps (GPU handoff, Job E) |

**Formulas** equal PR #14 (`bayes_kl_gated`) and m174.py. Deviations: bf16 softmax weights are captured instead of recomputed in float32; the
timeline is summed in float64 on the CPU (reproducible); the bias is added in float32; layers 29 / 35 / 41 get layer 23's bias, but only layer
23's own attention is probed; the probe is the full plain read; extra arms raw, raw_nogate, other. Timestamp parser vs PR #14: 0 mismatches on
1,549 LVBench stems.
**Checks**: the exact bias test covers layer 5 (simulated bf16 error 0.0026 at most against the 0.02 limit); later layers rest on "-inf bias =
store hidden".
