## Text memory pilot (user's screenshot design, 2026-10-24)
Design: 4 s windows / 3 s stride at 2 fps (8 frames, 320x240) verbalised by Qwen3.5-9B into Content + Logic lines (textmem_cap.py; static gate kept 96,838 of 101,260 windows);
ADD / MERGE k / SUPERSEDE k / NOOP decided by the same model as text, candidates = 3 most recent + 3 BGE-M3-nearest live items (textmem_ops.py; Mem0-style two calls instead of one);
storage budget 8192 / 2048 text tokens replayed offline from the unbounded log with eviction policies; Step 4 = online-trained head (<35k params, low-rank similarity + feature weights + low-rank predictor,
reuse BCE + next-window cosine, one clipped SGD step per window on current + 128 replay from a 512 reservoir), retention = EMA of predicted reuse (textmem_qa.py). Qwen3.5-9B reads the notes as text; same letter scoring as lvb_store.
Hypotheses: H1 8k text >= our KV store (later-use 5% + window, 0.494); H2 Step 4 trained - frozen >= +0.02 with CI excluding 0.
Results (1114 MCQ / 76 videos, video bootstrap): full KV 0.597, KV store 0.494, window 0.386; all descriptions unbounded (95k tokens) 0.460; managed unbounded (15k) 0.399;
best 8k (descriptions only, coverage eviction) 0.391: minus KV store -0.102 [-0.137,-0.068], minus window +0.005 [-0.031,+0.043]. Memory operations hurt: managed minus all descriptions (both unbounded) -0.060 [-0.086,-0.033].
Step 4: trained minus frozen +0.005 [-0.011,+0.022] at 8k, +0.001 [-0.022,+0.024] at 2k; it learns its own objective (reuse AUC 0.93 vs 0.85) but QA does not move. Ops: MERGE 78,491, ADD 16,840, SUPERSEDE 1,485, NOOP 22.
Largest losses vs KV store: reasoning (0.433 vs 0.540, unbounded text), temporal grounding, key information retrieval. Check: cached prefix vs single forward agree on 0.980 of predicted letters.
Both hypotheses falsified. Files: textmem/summary.md, textmem/qa/p*.jsonl, textmem/qa/step4_p*.jsonl, analyze_textmem.py.
