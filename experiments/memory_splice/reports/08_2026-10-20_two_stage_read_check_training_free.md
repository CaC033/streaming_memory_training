## Two-stage read check, training-free (2026-10-20, landmark.py, analyze_landmark.py)
Store: every evicted chunk keeps 5% of its raw visual KV chosen by later-use attention (question-agnostic), plus one landmark (mean key) per chunk.
NExT-QA splice test, 4K window, q at 240/480 s. Mean 25.7 evicted chunks, 924 stored tokens; two-stage reads top-3 chunks (107 tokens).
Stage-1 evidence recall in top-3: landmark 0.256, exact scoring with all keys 0.337 (random ~0.12).
Accuracy all / memory-dependent: none 0.477 / 0.379; one stage, all stored (924 tokens) 0.648 / 0.711; one stage, same read budget (107) 0.523 / 0.491;
two stage landmark 0.553 / 0.543; two stage exact 0.587 / 0.586; two stage true evidence chunks 0.655 / 0.711; two stage landmark reading all tokens of chosen chunks 0.643 / 0.681.
two stage landmark - one stage same budget +0.030 [-0.005,+0.062]; all stored - none +0.172 [+0.125,+0.217] (+0.332 memory-dependent).
Key point: a training-free store of 5% raw tokens per evicted chunk (later-use selection, question-agnostic, read all) recovers ~3/4 of the none->full-KV gap
(full KV ~0.70 in tsel), beating option B (0.580) and option C v1 (0.550). This is an H2O-style eviction baseline that any trained memory must beat.
Two-stage reading only matters when the store is too large to read; training-free landmarks pick evidence chunks poorly.
