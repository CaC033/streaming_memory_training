## Re-feeding factorial: answer-time state x window x evidence encoding (lvb_fact.py, results/lvb_fact, 2026-10-24; OFFLINE mechanism check, uses annotated evidence)
Same stream and the same 974 questions as lvb_reenc (evidence <= 600 s, fully evicted). "Clean evidence KV" = evidence chunks re-fed from the prompt-only state at original positions (the KV of condition 3). 8 parts (jobs 33748738-45), all 76 videos.
| Cell | Answer-time DeltaNet state | 4K window | Evidence KV | Acc |
|---|---|---|---|---|
| 1 (replicate of 0.619) | whole video | yes | stored in stream | 0.617 |
| 3 (replicate of 0.672) | prompt only (fresh) | no | clean | 0.677 |
| A | whole video | yes | clean | 0.639 |
| B | fresh | yes | clean | 0.495 |
| C | whole video | no | clean | 0.648 |
| D | previous video's final state (n=872) | yes | clean | 0.614 |
Paired (video bootstrap): 3-1 +0.060 [+0.035,+0.084]; A-1 +0.022 [+0.000,+0.041]; C-A +0.009 [-0.011,+0.030]; 3-C +0.029 [+0.006,+0.050]; A-3 -0.038 [-0.061,-0.014]; A-D +0.021 [+0.001,+0.040]; B-3 -0.182 [-0.214,-0.147].
By span, A-3: 0-30 s -0.033 (n=658), 30-120 s -0.047 (n=211), 120-600 s -0.048 (n=105).
Reading:
- The 3-1 gain splits into clean encoding of the evidence (+0.022, borderline), removing the window given the whole-video state (+0.009, n.s.) and answering from a fresh instead of the whole-video state when the window is absent (+0.029). lvb_reenc's "it is the state, not positions" holds for positions; "the state" is two parts: the state the evidence is encoded under and the state the question is answered under.
- B is not a window-only test: a fresh state next to window KV computed under the whole-video state is a mismatch and collapses (-0.18); consistent with clearing the state with a store present (-0.035, Trained state).
- Pre-registered kill for "encode clean, answer with the whole-video state + window" (storyline version): A-3 < +0.01 -> KILLED (-0.038); A-1 < +0.03 -> KILLED (+0.022).
- State content: own state beats another video's by +0.021 [+0.001,+0.040]: the whole-video state carries a little content, at the edge of significance.
- Caveat: oracle evidence only. With non-oracle retrieval, whole-video context may still help when evidence is missed; not tested here.
