## Option C routing checks before full training (2026-10-20)
Check 1 (data stresses routing), interrupted-evidence splices, K=4, positions >= 120 s after evidence (n=899; the earlier 'identical window-only logits'
criterion is invalid across GPU types: only 125/899 identical): fixed cosine merge 0.593, learned routing v1 0.586, single item 0.561, keep last 4 0.552,
no memory 0.549, window only 0.496, full KV 0.747. cosine - keep last 4 +0.041 [+0.013,+0.070]; learned v1 - cosine -0.007 (n.s.); learned - blacked +0.042.
Re-analysis of option C v1 / B on normal splices with the distance criterion: C memory - cleared +0.056 [+0.024,+0.088]; real - blacked +0.082; vs control +0.051;
memory-dependent subset C - B +0.080 [+0.003,+0.158].
Check 3 (gradient, memc3.py Writer3 fast-weight items, 30 samples): fixed 'new'=1 -> everything merged into one item, posterior entropy 0.002,
routing grad ~1e-4 vs projections ~6; background-relative error with sigma 0.02 -> routing grad 6e-2 but drifts to always new+replace (FIFO-like) within 30 updates.
Reconstruction loss (next 2 chunks' queries vs evicted raw KV) is an effective signal: with it CE memory 1.03 vs cleared 1.31; without it memory 1.50 vs cleared 1.25 (memory hurts).
Its recency bias likely pushes routing to FIFO.
Check 2 (training-free, Breakfast, bf_err2.py + bf_off.py on cached features results/bf_err2/feats.pt): pair AUC same vs other dish (16 s, layer 0): ridge reconstruction 0.917,
sparse expanded keys 0.921, next-frame 0.880, next-frame sparse 0.899 (cosine ~0.85). But as an online merge/new rule against a fixed 'new' error or a background reference,
dense / sparse reconstruction collapse to 1 item or 1 item per segment. Interleaved dishes ARI: cosine 0.647 (L0) / 0.524 (L16); next-frame + sparse keys 0.331 (L0) / 0.675 (L16);
8 s: cosine 0.517 vs best error rule 0.099. Actions within a video: no rule above 0.22.
Conclusion: error-based routing does not reliably beat cosine without training; linear k->v autoassociation is content-agnostic and item size confounds errors.
NOTE: SBATCH --time lines placed after an 'export' were ignored (default 10 min) for be/be2/bo jobs; fixed by moving them into the header.
