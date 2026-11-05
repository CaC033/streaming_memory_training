## Option C step 1: training-free check of the memory write rule (2026-10-20)
Segment key = mean over visual tokens of Qwen3.5-9B hidden states (layers 0..32; layer 0 = vision encoder output), each segment encoded alone, centred on train mean.
Scripts: seg_embed.py / bf_embed.py (embeddings -> results/segemb, results/segemb_bf), seg_rule.py / bf_rule.py (simulation), bf_resid.py.
Rules: (a) compare with memory items: cosine to item key (running sum of members) >= threshold -> merge, else new item; (b) compare with previous segment only.
Thresholds tuned on train split (NExT-QA train videos; Breakfast P03-P08), reported on test (NExT-QA test videos; Breakfast P09-P15). Layer 0 reported (fixed, not test-selected).
| test | segment | pair AUC | previous-segment rule ARI | memory rule ARI | returns merged correctly |
| NExT-QA, 6 different videos each split in 2 visits, interleaved | 16 s | 0.997 | 0.416 | 0.946 | 0.95 |
| NExT-QA same | 8 s | 0.994 | 0.512 | 0.958 | 0.96 |
| Breakfast, 4 dishes of same person/kitchen interleaved | 16 s | 0.854 | 0.401 | 0.654 | 0.86 |
| Breakfast same | 8 s | 0.832 | 0.261 | 0.420 | 0.89 |
| Breakfast same | 4 s | 0.785 | 0.171 | 0.406 | 0.68 |
| Breakfast, actions within one video (same vs different action, non-adjacent) | 16/8/4 s | 0.54/0.56/0.55 | <=0.26 | <=0.21 | - |
Removing scene (global, per-video, or running mean) leaves action AUC 0.48-0.55.
Conclusions: comparing with memory items (not the previous segment) is clearly better whenever content returns; the untrained mean-pooled key encodes scene/video identity,
not events within a scene; shorter segments make the untrained key worse. => route items by scene key, keep event detail as token content inside the item
(token-level novelty for merge), or learn the key. Mean pooling of hidden states is not an event representation.
