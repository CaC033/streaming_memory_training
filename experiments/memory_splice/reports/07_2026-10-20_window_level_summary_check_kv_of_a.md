## Window-level summary check: KV of a text summary prompt after each chunk, training-free (2026-10-20, gist.py, analyze_gist.py)
Prompt ' In summary, this part of the video shows' (9 tokens) inserted after every 16 s chunk (positions shifted), same stream for all conditions; 4K window, q at 240/480 s.
Mean counts: evidence 2486 visual / 31 summary tokens; all evicted 18447 visual / 231 summary tokens (25.7 chunks).
Accuracy all / memory-dependent: none 0.475 / 0.418; evidence summary tokens 0.475 / 0.431; evidence random visual same count 0.492 / 0.457; evidence random 5% 0.552 / 0.582;
all evidence tokens 0.700 / 0.841; all evicted summary 0.458 / 0.435; all evicted random visual same count (231) 0.505 / 0.487; all evicted later-use same count 0.518 / 0.543; full KV 0.645 / 0.763.
Summary vs none +0.000; all-evicted summary vs random same count -0.047 [-0.073,-0.020]; later-use vs random +0.013 (all) / +0.056 [+0.000,+0.112] (memory-dependent);
random (unknown evidence, 1.25% of evicted tokens) vs none +0.030 [+0.010,+0.052] / +0.069.
Note: inserting the prompt after every chunk lowers full-KV accuracy (0.645 vs 0.700 without prompts).
Conclusion: without training, the LLM does not put a window's content into the KV of trailing summary tokens; window-level summary tokens need training (gist / beacon style).
