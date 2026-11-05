## LVBench "how many" with evidence > 30 s: denser frames (Exp: zoom2, job 33303905)
Question: are the 65 how-many questions whose annotated evidence span exceeds 30 s near chance only because uniform sampling gives too few frames?
Setup: Qwen3.5-9B, thinking off, width 448, evidence span ±2 s, frames at 1 fps or 2 fps, at most 512 frames (uniform within the span if the cap is hit), video then question, A-D letter logits. Scripts cache_zoom2.py, run_zoom2.py, zoom2.slurm, zoom2_analyze.py; output results/lvb_howmany_zoom_dense.json and _rows.json.
Median span 1062 s; median frames 512 at both rates (cap hit for 35/65); median tokens at 2 fps 31k.
Accuracy (bootstrap 95% CI; chance 0.25):
- all 65: uniform 768 over the whole video 0.32; 32 frames in span 0.29; 1 fps 0.34; 2 fps 0.42 [0.29,0.54]; 2 fps minus uniform 768 = +0.09 [0.03,0.17]
- span 30-120 s (n=23): 0.26 / 0.26 / 0.30 / 0.43; 2 fps minus uniform +0.17 [0.04,0.35]
- span 2-10 min (n=8): 0.75 / 0.63 / 0.50 / 0.75
- span >10 min (n=34): 0.26 / 0.24 / 0.32 / 0.32 (1 fps and 2 fps both capped to the same 512 frames)
- 2 fps not capped (n=30): 0.37 -> 0.50; capped (n=35): 0.29 -> 0.34
- 2 fps predictions lean to D (26/65 vs 14 true D).
Reading: frame density explains part of the failure. When the whole span is seen at 2 fps, accuracy (0.50) is close to the short-span questions after zoom (0.52 for spans <= 5 s), so short-span accumulation is not clearly worse than snapshot counting. Spans over 10 min (median 3383 s, range 838-6276 s) stay near chance at 512 frames (~0.15 fps); this run cannot separate span length from frame density there. n is small.
