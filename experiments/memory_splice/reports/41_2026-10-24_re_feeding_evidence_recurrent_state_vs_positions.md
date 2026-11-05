## Re-feeding evidence: recurrent state vs positions (lvb_reenc.py, results/lvb_reenc, 2026-10-24; OFFLINE mechanism check, uses annotated evidence)
LVBench, 974 questions (evidence span <= 600 s and fully evicted), 76 videos, same streamed chunks re-fed. Accuracy: window 0.370;
(1) whole-video state + window + evidence KV 0.619; (2) whole-video state + window + evidence re-fed after the current position 0.624;
(3) fresh state, evidence re-fed at original positions 0.672; (4) fresh state, re-fed at small positions 0.669.
Paired (video bootstrap): 2-1 +0.005 [-0.017,+0.028]; 3-1 +0.053 [+0.030,+0.077]; 4-3 -0.003 [-0.013,+0.007]; 3-2 +0.048 [+0.022,+0.074].
By span: 0-30 s 3-1 +0.056; 30-120 s +0.071; 120-600 s +0.000 (n=105).
Conclusion: the evidence-only advantage comes from the DeltaNet recurrent state having seen the whole hour; positions do not matter (RoPE is relative);
re-watching with the old state does not help. The early partial result (76 q, -0.019) was noise.
