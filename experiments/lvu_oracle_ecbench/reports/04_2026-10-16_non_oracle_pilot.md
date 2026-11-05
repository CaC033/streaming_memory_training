## Non-oracle pilot (2026-10-16, job 33164378 array 0-3; run_nonoracle.py; results/nonoracle_v1)
Same 22 questions. Whole video cut into 30 s grid segments (median 113, max 252); per segment one prefill of [q-intro, clip, 'Does this clip contain anything
relevant to answering the question? Answer yes or no.'] -> p_yes = sigmoid(logsumexp(yes ids) - logsumexp(no ids)) at the last position.
N_thr = segments with p_yes > 0.5, top 32 by p_yes; N_top = top 2|E| by p_yes (budget borrowed from annotation, diagnostic only);
both answered in the C1 layout without the 'Below are N clips' count. C1noN = oracle segments without the count. C0d = 768 uniform frames (std order / q-first);
C0m = uniform frames matched to N_thr's frame count (q-first). Frames for all conditions come from the same 1 fps decode.
Detection: 3,073 segments, 94 evidence (3.1%); pooled AUC 0.84, per-question median AUC 0.94; but p_yes > 0.5 on 75/140 segments on average (precision 0.18),
recall of N_thr 0.77 (32-segment cap), recall of N_top 0.51 (many p_yes saturated near 1).
MAE (exact/22, within +-1): always-4 2.32 (7, 12); C0d_std 2.23 (2, 10); C0d_q 2.00 (5, 11); C0m 2.18 (4, 11); N_thr 2.00 (4, 8); N_top 2.32 (4, 9); C1noN 1.68 (3, 12); C1 1.86 (4, 11).
Paired dMAE: N_thr-C0d_std -0.23 [-1.00,0.50]; N_thr-C0m -0.18 [-0.95,0.55]; N_top-C1noN +0.64 [0.09,1.32]; C1noN-C1 -0.18 [-0.55,0.05];
C1noN-C0d_std -0.55 [-0.95,-0.23]; C0d_q-C0d_std -0.23 [-0.50,0.00]; C1noN-always4 -0.64 [-1.59,0.18].
Reading: the per-segment yes/no ranks evidence well but is over-confident (half of all segments pass 0.5), so selection carries many irrelevant segments and the
end-to-end gain over default uniform sampling is small and not significant; oracle localisation (C1noN) does beat default. Removing the clip count did not hurt C1
(no sign that the count leaked the answer). All conditions sit near the always-4 constant baseline: Qwen3-VL-8B on EC-Bench counting is close to floor.
Next: rank by stored log-odds (not rounded probabilities) with adaptive k; check floor with a stronger model (Qwen3-VL-30B-A3B on disk).
