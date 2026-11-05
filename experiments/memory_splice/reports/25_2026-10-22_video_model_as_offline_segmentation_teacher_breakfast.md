## Video model as offline segmentation teacher, Breakfast (bf_vlmseg.py, bf_vlmseg_an.py, 2026-10-22)
54 test videos (P09-P15 cam01, 28-160 s). Model watches the whole video (1 fps) and writes 'start-end: action' lines; same name for recurring actions.
Qwen3.5-9B / Qwen3-VL-8B: 1 s ARI by action name 0.190 / 0.177 (by segment index 0.276 / 0.280; uniform split with the same count 0.287 / 0.227);
boundary F1 +-2 s 0.312 / 0.374 (uniform 0.331 / 0.358), +-5 s 0.433 / 0.421 (uniform 0.475 / 0.447); 16 s chunk ARI 0.244 / 0.226 (earlier online summary-token cosine 0.320);
segments 12.9 / 17.8 vs ground truth 6.9; repeated names 10.4 / 14.0 vs 1.7 (hallucinated alternating cycles on a fixed time grid).
Conclusion: whole-video timestamped segmentation by these models is no better than a uniform split; not usable as a teacher. Qwen3.5-35B-A3B is no longer on disk.
Next: per-clip action question + grouping by answer text (bf_vlmclip.py).
