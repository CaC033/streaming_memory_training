# Review of ovo-174 (m174.py, an174.py, m174.slurm), 2026-12-18

Independent reviewer (a separate agent call that did not write the code), before any GPU job. It read m174.py against m161.py, m170.py,
the library chain and PR #14's qdenoise_opt.py (0ee55de); rebuilt m174.py from m161.py with the build script (byte-identical); ran the
ported functions and the PR's own source through a numpy stand-in on 40 random cases; ran the timestamp parser and the PR's parser on
all 1,549 LVBench question stems; ran an174.py on synthetic output. It could not run the script itself (no GPU, no torch).

**Verdict: READY AFTER FIXES** (one design fix; no crash or formula bug found).

## Must fix (done before the smoke)
1. The control read took the bias of the NEXT question of the video. LVBench question ids follow evidence time (median correlation
   0.85 over the 20 videos): for 160 of 314 questions the next question's evidence is within 60 s (half-way round the list: 48).
   The control would have pointed near the question's own evidence. Fixed: partner = the question half-way round the video's list;
   its id is saved (meta.other_id); an174.py also prints sub - other for pairs whose evidence is more than 60 s apart.

## Should fix (all done before the smoke)
2. No smoke check could fail if the bias never reached the read or hit the wrong columns. Added: (a) a bias of -inf on all stored
   columns must equal a read with the stored entries removed (m104lib.masked_kv; letter scores within 0.5) and must differ from the
   plain read by more; the sub read must differ from plain for at least one question; (b) keys are recorded per token in the reference
   stream (stream100 hook) and every stored column must equal the key of the token the bookkeeping names (otok), exactly.
3. The per-second sum of the template part is now saved (q<id>_L<layer>_ctmpl), so the premise "the template part is the same for
   every question" is tested offline (an174.py: correlation between questions of one video).
4. an174.py: rule R1 now uses the per-layer enrichment (divided by the share of STORED ENTRIES in the evidence seconds), not the
   smoothed-timeline row (divided by the share of seconds; a memory that keeps more entries in evidence seconds raises it without
   any attention effect); questions without a stored entry in their evidence seconds are counted separately; the mean lowest /
   highest bias per read is printed; R2 needs sub - other > 0.
5. The token-prefix check compared all question+options tokens exactly; a last option ending in punctuation can join the next
   newline into one token. Now all but the last content token are compared; the count is written into every video row.
6. m174.slurm does not create the log folder: it is created before sbatch (noted in the job file).

## Checked and fine
- Diff against m161.py: only the listed edits; every name the new block uses exists.
- Probe = PR compute_probe_token_stats = m170._qcap (mask, softmax over all keys, column slice, head grouping); read-only.
- Port against the PR: timelines within 1.2e-5 relative, bias within 6e-6, judge layers and compression scale identical. One
  numerical difference: the PR rounds each layer's KL to 5 decimals before the layer weights. Timestamp rule identical on all stems.
- BIAS cleared after every biased read; outputs atomic; finished videos skipped; an174.py rotation, bootstrap, flips correct.

## Notes for reading the result
- `sub` vs `raw` isolates the projection in the formula but not in strength: a flat raw timeline gives a small gate and a weak bias,
  so `raw` may simply equal `plain`. Read sub - raw together with the enrichment table and the bias strength; `other` has the same
  strength distribution as `sub` and is the cleaner accuracy control.
- 48 of the 314 question stems contain a time; for 47 the +-20 s window of PR #14's timestamp rule covers the evidence span.
