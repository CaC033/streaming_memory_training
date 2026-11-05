## Detail retention check: which evicted evidence tokens to keep as raw KV (2026-10-20, tsel.py, analyze_tsel.py)
NExT-QA splice test 300 q, 4K window (native state carried), questions at 240 and 480 s after evidence (fully evicted). Kept a fraction of the evidence
chunks' raw KV (original RoPE positions) prepended to the window. NOTE: selection is within the known evidence chunks only (budget allocation across
segments not tested). Accuracy (all / memory-dependent 116 q): none 0.480 / 0.379; all evidence KV 0.742 / 0.871; full KV 0.700 / 0.793.
5%: random 0.587 / 0.595; uniform 0.590; novelty 0.592; later use (attention from later chunks while in window, H2O-style) 0.643 / 0.677 (+0.057 [+0.020,+0.095] vs random);
coverage (k-center) 0.560; question-aware upper bound 0.730 / 0.853 (+0.143 vs random). Attention recall of teacher question attention: random 0.05, later use 0.19, upper bound 0.40.
10%: random 0.643, later use 0.670, upper bound 0.733. 25%: random 0.667, later use 0.698, upper bound 0.738.
Conclusions: raw KV of even 5% of evidence tokens recovers ~40% of the none->all gap; among question-agnostic rules only later use beats random; novelty/coverage/uniform ~ random;
large headroom for a learned selector (upper bound +0.14 at 5%).
