## Evo-1 answer-time fresh rebuild from stored input embeddings (lvb_rebuild.py / analyze_rebuild.py, results/lvb_rebuild, results/lvb_rebuild_summary.txt; 1114 q, 2026-10-25)
Store post-merger input embeddings (8 KiB/token) instead of KV (32 KiB/token); at answer time re-encode them with a fresh state.
- Stored KV + window + carried state: 2k 0.443, 4k 0.475, 8k 0.506, 12k 0.515. Re-fed 8k embeddings under the carried state 0.503. Fresh rebuild 4k / 8k / 12k: 0.472 / 0.520 / 0.539; fresh window only 0.348 (carried 0.386).
- Equal tokens C8k - A8k +0.013 [-0.015, +0.042] (pre-registered kill: KILLED). Compute-matched C8k - B8k +0.017 [-0.006, +0.039]. Equal bytes C8k - A2k +0.076 [+0.044, +0.110]; dose C12k - C4k +0.066 [+0.045, +0.089].
- Post hoc: video >75 min (n=403) +0.052; evidence >30 min before the question +0.000. The only advantage is storage density (4x tokens per byte), paid for by re-encoding 8-16k tokens per question.
