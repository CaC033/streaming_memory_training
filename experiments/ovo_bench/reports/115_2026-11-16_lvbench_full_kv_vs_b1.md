# T001 (ovo-115) — Full KV versus bounded retention on LVBench

0.8B, 2B and 4B each ran on all 103 videos (1,549 questions). Both conditions used the same video and GPU for each pair. The frozen models used bf16, 2 fps, end-of-video questions and 48-chunk full-KV prefill. The bounded store moves detail entries to the first half of the full-attention layers and retains the prefix and recent window in the other half. Its total budget averages 8,192 entries per full-attention layer. There was no training.

## Results

Full minus B1 is a difference in correct answers with a 95% video-bootstrap interval (10,000 resamples).

| Size | Questions | Full KV | B1 | Full − B1 [95% CI] | Spearman ρ (p) | ≤39 min | >39 min | Source |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 0.8B | 1,549 | 689 (44.5%) | 679 (43.8%) | +10 [-25, +45] | -0.07 (0.460) | +5 [-5, +15] (280 q) | +5 [-30, +39] (1269 q) | Paired within job |
| 2B | 1,549 | 583 (37.6%) | 686 (44.3%) | -103 [-144, -63] | +0.15 (0.132) | -25 [-42, -9] (280 q) | -78 [-115, -41] (1269 q) | Paired within job |
| 4B | 1,549 | 933 (60.2%) | 877 (56.6%) | +56 [+30, +83] | +0.27 (0.007) | -2 [-12, +7] (280 q) | +58 [+35, +81] (1269 q) | Paired within job |
| 9B | 1,533 | 914 (59.6%) | 866 (56.5%) | +48 [+19, +78] | -0.05 (0.620) | +11 [-2, +24] (280 q) | +37 [+12, +63] (1253 q) | Existing, cross-job/cross-script (ovo_stream4 full KV, m70 B1) |

On the 1,533 common questions, the full-minus-bounded differences for 0.8B, 2B, 4B and 9B respectively were +10 [-26, +45], -103 [-144, -63], +56 [+30, +83], +48 [+19, +78]. The 9B comparison reuses two scripts and job sets and omits the longest video's 16 questions. Counts of questions only full KV / only B1 got right were 0.8B 130/120, 2B 174/277, 4B 135/79, 9B 157/109.

## Runs and controls

- Spartan preflight and retries: 35072520, 35072532–33, 35101072–75. Official new results came from GCP with `m115a.py`: 0.8B `t001-a100-08b-spot`, 2B `t001-a100-eval`, and 4B `t001-a100-4b-spot` (24 short videos), `t001-a100-4b` (25), `t001-a100-4b-parallel` (28), and `t001-a100-eval` (26). The attempted Spot replacement `t001-a100-4b-short-c` produced no outputs. For 4B, the timings within successful video files sum to 17.39 GPU-hours and peak allocation was 60.6 GB. The three new sizes sum to 40.29 timed GPU-hours, excluding VM setup, decoding outside timers, and failed or interrupted attempts.
- The 4B answer-cache change passed an exact short-video score check on 40 GB and 80 GB A100s. It removes the appended question cache on restore. The attempted split-model path changed some scores. All official 4B outputs used a single GPU per video and the same evaluation script hash.
- The loader verified question IDs, paired scores and the bounded budget. No own-video versus other-video control was part of this benchmark comparison. The archived 9B conditions use different prefill batching, question attention and bounded-store code.

Benchmark comparison complete. Per-type and common-question tables are in `results/r115/an115_out.md`, with scores by question in `results/r115/t001_perq.csv`.
