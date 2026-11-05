## LVBench: general memory at a fixed total budget of 4096 tokens (lvb_mem.py, analyze_lvm.py, results/lvm, 2026-10-23)
76 videos / 1114 MCQ, base model stream (memory used only at answer time, not shown to later chunks), raw details per-chunk equal quota of top-10% later-use candidates. Writers trained on NExT-QA interrupted splices (fixed-time routing).
- window 0.385; raw 4096 0.477 (raw 4032 0.476, 3840 0.472, 3072 0.466).
- memory + raw minus raw 4096 (video bootstrap): QA-only 16x4 -0.022 [-0.034, -0.008]; reconstruction 16x4 -0.023 [-0.041, -0.004]; 16x16 -0.029; 64x4 -0.025 [-0.040, -0.011]; 64x16 -0.034 [-0.052, -0.017].
- memory + raw minus raw at the same raw cap: -0.021 to -0.024 (all significant) -> the general memory actively distracts, not only costs budget.
- memory alone minus window: -0.009 to -0.021 (n.s. to marginal).
- summarization (n=28): raw 0.393 vs memory configs 0.393-0.464 (too few to conclude).
- Conclusion: memories trained on NExT-QA splices do not transfer to hour-long LVBench and hurt by about 0.02. Caveats: train/test mismatch (memory visible during the stream in training, not here); domain shift.
