## Which details to drop: per chunk vs per segment, equal vs by need (detail_alloc.py, analyze_dal.py, results/dal_*, 2026-10-22)
Interrupted test 300 q x 3 asks; K=4 general units (c6_sem with semantic routing, c6_time with fixed-time routing) + raw cap 256 / 512, no manual removal.
need of a chunk = relative error of attention outputs (32 own-token probes, 8 full layers) when its candidate details are replaced by its unit.
- memory + raw, differences vs per-chunk equal quota: all within -0.015..+0.004 (n.s.) for both routings and both caps. Per-segment by-need keeps more evidence tokens (512: 150 / 156 vs 132) but QA is unchanged.
- need is saturated: evidence chunks 0.93 / 0.97 vs other chunks 0.90 / 0.93 -> a 16-token unit for ~6 chunks reconstructs almost none of the token-level details, so need carries little information.
- memory on top of per-chunk raw: +0.004 / +0.009 (semantic, 256 / 512), +0.018 / +0.004 (fixed-time), n.s.
- Conclusion: segment-aware detail allocation gives no QA gain in this test bed; the general units are too coarse (relative error ~0.9) to stand in for any chunk's details.
