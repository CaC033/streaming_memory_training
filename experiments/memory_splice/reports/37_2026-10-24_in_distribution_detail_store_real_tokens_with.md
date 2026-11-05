## In-distribution detail store: real tokens with counts (ev_rep.py, results/evrep, 2026-10-24)
300 clean test streams, 899 asks; every evicted token kept (mean 17,564), base model, window 4096. Representative = a REAL evicted token repeated
count times (== +log(count) on its attention score; checked equal to duplication, max diff 4e-16). Groups: greedy, most-used token first, members =
tokens of the same scope with cosine of layer-23 input states > threshold. Scope = online segment (layer-23 chunk-mean change > 0.08) unless stated.
- full 0.751, window only 0.542.
- All evicted as representatives (no budget): similarity 0.95/0.9/0.85/0.8 -> 0.750/0.758/0.756/0.749 (stored 99/94/83/69%), KL to full <= 0.009;
  0.7 0.732 (41%), 0.6 0.727 (22%), 0.5 0.710 (11%, -0.041 [-0.078,-0.009]). Graceful; no collapse. Counted once vs counted, and most-recent vs
  most-used member as representative: no difference at this level.
- Fixed number of stored tokens B (paired vs exact most-used): groups at similarity 0.7 counted: 128 +0.034 [+0.002,+0.069], 256 +0.039 [+0.006,+0.076],
  512 +0.033 [+0.000,+0.068], 1024 +0.016 n.s.; KL lower at every B (significant). Counted once: +0.011/+0.019/+0.022*/+0.016 -> part of the gain is
  diversity, counts add ~+0.01. Equal share per segment (content-blind): 128 -0.072 (sig), neutral at 256-1024.
  Levels: 512 exact 0.651, groups 0.7 0.684, full 0.751.
- Grouping scope at 512 / 0.8: within chunk +0.001 vs within segment; whole stream -0.011 n.s. -> segmentation does not matter for this store.
- Single-layer question readout error vs answer KL across conditions: Spearman 0.66 per ask (0.60 pooled) within this in-distribution family.
**Online read-distance proxy (merge_cost2.py, results/mcost2):** queries of the next 3 chunks (pair still inside the window) vs future read distance:
Spearman 0.769 (within segment 0.801), boundary AUC 0.762; next chunk only 0.624/0.608; layer-23 change 0.515/0.331.
**Code check of train/eval mismatches:** confirmed - train_c4.py uses stream4 (memory prepended for every later chunk; raw store 'seg' labels),
ev_route/lvb_route never show memory to later chunks and use per-chunk raw labels with top-10% candidates.
