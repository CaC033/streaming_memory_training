## Audit of the LVBench question-aware upper bound in lvb_seg.py (2026-10-24, code reading only)
- The question hidden states used for scoring come from answer() on a copy of the WINDOW cache (cq = deepcopy(cache)), not from the full cache cA:
  the question tokens never saw the evicted video, so the scores are retrieval by a question without context, not the attention the full-KV model uses.
- Scores sum attention of ALL question tokens (instruction, question, all options, template) over all heads and all 8 full-attention layers, and one shared
  token set is kept for every layer.
- Scores use cA keys, but the KV put back comes from the windowed stream (different context when computed); minor.
=> 'question-aware 4096 upper bound 0.573 < full KV 0.601' does not establish that question attention cannot locate evidence; it is a weak bound.
Related prior evidence on the recurrent state: clearing the base DeltaNet state with a raw store present costs -0.035 on LVBench and -0.08 on NExT-QA
(section 'Trained state / Option C memory + raw details'), so the whole-video state is useful there; 'whole-video state + ALL evidence KV' was never run.
