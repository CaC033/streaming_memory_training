## Routing accuracy vs true source video (route_diag.py, analyze_route.py, results/route_*, 2026-10-22)
Interrupted splices, 300 q x 3 asks; at ask time ~24.5 evicted chunks from ~9.6 source videos (evidence ~5 chunks).
- max 4 items: evidence visits in the same item semantic untrained 0.938 / trained (c6_sem) 0.950 / fixed-time (c6_time) 0.584; ARI vs source video 0.317 / 0.331 / 0.261; share of the evidence item's chunks that come from the evidence video 0.246 / 0.251 / 0.280.
- max 2 items: same item 0.986 / 0.992 / 1.000; ARI 0.078 / 0.072 / 0.028; purity 0.183 / 0.183 / 0.178.
- Semantic routing joins the two visits mostly because it builds one large mixed item (~20 chunks, ~75% from other videos): cosine threshold 0.6 too lenient + pair-merging when full. Training barely changed routing. Explains why semantic units' general memory was not better than fixed-time units (diluted evidence summary).
- Next: more, smaller items at the same total tokens (e.g. 16 x 4), routing supervised by same-source-video labels from the constructed streams, and eviction instead of forced pair merges.
