## What counts as "the same unit": Breakfast check and task-defined merge cost (2026-10-24)
**Breakfast (bf_bq.py, results/bf_bq_K{4,8}.csv; 40 test videos, 368 chunk pairs, action-change base rate 0.35; thresholds = quantiles of train-person change).**
Action-change AUC: mean visual states 0.55-0.61, summary-token states 0.57-0.66. Action ARI: fixed time 0.257 (4 units) / 0.208 (8 units); best summary
config ~0.27 / 0.26 (best of 24 configs, selection bias); visual means 0.10-0.18. Dish ARI: all boundary features 0.26-0.41 vs fixed time 0.13-0.17.
Conclusion: action labels are a sanity check only; fixed time ties on action ARI, so the metric rewards even cuts.

**Merge cost (merge_cost.py, results/mcost/; 60 clean test streams, 2256 adjacent chunk pairs, 891 across a segment boundary).** Later queries = 64
random tokens per layer from chunks k+6..k+13 (pair already evicted); reference = their attention over the pair's exact tokens; writer runs/c8_bound8L.
- Writer memory reproduces the pair poorly: relative error 1.197 (two units) vs 1.203 (merged); 1-cos error 0.404 vs 0.411. Merging adds only ~2% on
  top of the per-unit loss -> per-unit fidelity, not grouping, dominates.
- Scale-free writer merge cost: boundary AUC 0.904; Spearman with layer-23 change 0.853 (within segment 0.729) - largely the same signal as the change feature.
- Writer-free readout distance (1-cos between what later queries read from chunk k alone vs chunk k+1 alone): boundary AUC 0.744; median within 0.164 vs
  across 0.248; 24.3% of within-segment pairs read more differently than the median boundary pair; 10.1% of boundary pairs read more alike than the median
  within pair. Spearman with layer-23 change 0.513 (within segment 0.317). Strongest at early layers (AUC 0.894 at layer 3, 0.869 at 7, ~0.58 at 27/31).
