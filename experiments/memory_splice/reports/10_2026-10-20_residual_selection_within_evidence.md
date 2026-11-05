## Residual (predictive-coding) selection within evidence (tsel_res.py, 2026-10-20)
Proxy gist = top 4 or 16 principal components of each evidence chunk's layer-3-input token states; score = residual norm. NExT-QA splices, 300 questions x 2 distances, 4K window, evidence evicted.
5%: random 0.587; later use 0.645 (+0.058 [+0.023, +0.093]); residual after 4 comps 0.552 (-0.035); after 16 comps 0.513 (-0.073 [-0.107, -0.037]); question-aware bound 0.730. 10%: random 0.643; later use 0.667; residual 4 0.590; residual 16 0.547; bound 0.733.
Memory-dependent subset 5%: residual 16 0.440 vs random 0.595 (-0.155).
Attention recall of residual = random (~0.05 at 5%); median rank correlation with question attention: later use 0.47, residual 4 -0.03, residual 16 0.07.
Conclusion: tokens a low-rank chunk summary cannot reconstruct are outliers, not what questions read; storing them is worse than random. The predictive-coding rule in this form is rejected. Caveat: PCA is a crude proxy for a trained gist; a trained gist's residual is untested.
