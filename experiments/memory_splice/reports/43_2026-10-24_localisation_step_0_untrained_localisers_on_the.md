## Localisation step 0: untrained localisers on the 974 re-feed questions (loc_index.py CPU job 33749923, lvb_probe.py jobs 33750441-48, analyze_loc.py, results/loc, results/loc_summary.txt; 2026-10-24)
Units = 16 s chunks; candidates = chunks evicted by question time (mean 245.3 per question); evidence = chunks overlapping [a, b] (mean 3.67). hit@k = at least one evidence chunk in the top k; cover@12 = share of evidence chunks in the top 12 (12 chunks ~ 7.7K tokens).
| Localiser | hit@1 | hit@3 | hit@12 | cover@12 |
|---|---|---|---|---|
| random | 0.013 | 0.047 | 0.161 | 0.055 |
| untrained mean hidden-state index, best layer (L31 input, chunk mean vs question-text mean; lab2 cache) | 0.065 | 0.155 | 0.356 | 0.222 |
| same, layer-8 max over frame pairs | 0.072 | 0.137 | 0.324 | 0.227 |
| yes/no probe, question first, middle frame pair of each chunk (2 frames 320x240, log p(yes) - log p(no)) | 0.189 | 0.320 | 0.528 | 0.324 |
| reference: full-context question attention, evidence-token recall of 8192 chosen tokens (lvb_route3, 884 of these q) | | | | 0.196 (4096: 0.128) |
Probe minus best index: hit@1 +0.124 [+0.093,+0.156]; hit@3 +0.165 [+0.125,+0.206]; hit@12 +0.171 [+0.124,+0.217] (video bootstrap).
Cost: the probe needs one ~200-token forward per stored chunk per question (~245 per question, ~49K tokens, ~1/3 of re-prefilling the hour); the index is free at answer time.
Reading: no untrained localiser reaches the recall a re-read pipeline needs to beat full KV (hit 0.74-0.81 by the reviewers' arithmetic); the probe's hit@12 0.528 is in the range needed to beat equal-byte KV stores (0.38-0.55). The index is ~2x random at hit@3.
Step 1 bar (pre-registered): a trained streaming index must beat the probe's hit@3 0.320 (or match it at a small fraction of its answer-time cost) to be worth a method.
