## LVBench failure analysis: where does full KV fail? (lvb_evonly.py, results/lvb_evonly, 2026-10-24)
Hypotheses stated before the run: H1 distraction (evidence-only beats full KV by >0.02 and fixes >=25% of its errors), H2 integration (long spans /
counting / summarization not helped by evidence-only), H3 perception (2 fps 448x336 beats 1 fps 320x240 on short spans). 1114 MCQ, 76 videos;
full KV / window / store from results/lvb_store (streamed 1 fps 320x240, questions at video end); evidence = [a-5, b+5] s, absolute timestamps.
- question only 0.277, window 0.386, store 5% 0.494, full KV 0.597, evidence-only 1 fps 0.650, evidence-only 2 fps 448 (spans <=120 s) 0.730.
- H1 supported (marginally): evidence-only minus full +0.053 [+0.020, +0.087] (video bootstrap); fixes 38.1% of the 449 full-KV errors, breaks 16.8%
  of the 665 correct ones (net +59 questions). Largest for key information retrieval +0.090 and entity recognition +0.083; spans <=30 s +0.068.
- H2 supported in direction: spans >10 min -0.032 n.s.; reasoning -0.053, summarization -0.049, temporal grounding -0.013 (all n.s.).
  Counting (125 q): full 0.368, evidence-only 0.416. Long-span errors are only 11% of full-KV errors.
- H3 supported: 2 fps 448 minus 1 fps 320 evidence-only (spans <=120 s) +0.060 [+0.034, +0.085] (3.3x tokens).
- Full-KV error classes: short span, wrong even with evidence at both resolutions 40%; fixed by evidence-only (locating/distraction) 38%;
  span >10 min 11%; fixed only by higher resolution 11%. 20% of the errors are answerable from the question alone.
