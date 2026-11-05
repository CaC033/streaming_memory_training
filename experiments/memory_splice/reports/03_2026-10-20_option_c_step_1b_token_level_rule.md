## Option C step 1b: token-level rule ('share of new-segment tokens explained by an item's tokens') vs cosine of means (2026-10-20)
Breakfast, tokens centred with NExT-QA token mean, item = union of member-segment tokens; token explained if max cosine to item tokens >= cut (or mean of max).
Thresholds tuned on P03-P08, reported on P09-P15 (200 streams of 4 same-person dishes, each in 2 interleaved visits). Script bf_tok.py (GPU) + bf_tokrule.py.
Interleaved dishes ARI (layer 0 = vision output): 16 s: previous-segment 0.386, items+cosine 0.672, items+tokens 0.770; 8 s: 0.301 / 0.550 / 0.695; 4 s: 0.247 / 0.498 / 0.411.
Layer 16: 16 s 0.356 / 0.422 / 0.703; 8 s 0.272 / 0.311 / 0.401. Pair AUC same vs other dish (16 s, layer 0): token 0.93 vs mean cosine ~0.85.
Actions within one video: token rule AUC 0.50-0.56 (same as mean cosine); ARI <= 0.21 for every rule. Frozen features at 1 fps / 320x240 do not separate actions in the same scene.
Conclusion: token-level comparison improves activity/scene-level matching at 8-16 s; event-level decisions cannot be made training-free -> learned routing (step 2).
