# MaLoW history-content control (2026-10-19)
Question: does MaLoW (arXiv 2610.22070, Qwen3.5-9B checkpoint zhuomingliu/MaLoW-Qwen3.5-9B rev 95efc98, code 8b2854b) use the CONTENT of the history it writes into LoRA weights?
Setup: official offline OVO evaluation flags (malow.video.eval build_command: 1 fps history up to 766 frames, 2-frame/2 s base window, greedy, 128 tokens), OVO-Bench backward split (EPM 297, HLD 186, ASI 148 = 631 questions), videos = MaLoW's ovobench-2fps-min64 archive. Base Qwen3.5-9B shard sizes match revision c202236. Only the encoder (history) frames were changed, through a patch of load_base_last_2seconds_c2l_video_frames_with_timestamps (run_control.py); the last 2 s and the question were unchanged.
Conditions: original history; black history (same frame count, all-black frames); swapped history (history of another question in the same subtask from a different source video, nearest question time, median |dt| 1 s); base Qwen3.5-9B alone with the last 2 s at 1 fps, no LoRA.
Results (accuracy; paired bootstrap 95% CI; McNemar discordant counts):
- original 0.659, black 0.658, swapped 0.659 (paper-style subtask mean 66.6 / 66.5 / 66.5; paper reports 66.4 backward, EPM 63.6 vs ours 63.0)
- original - black +0.002 [-0.008,+0.011] (5 vs 4); original - swapped +0.000 [-0.010,+0.010] (5 vs 5); same answer 99% / 98%
- by subtask: EPM 0.630/0.623/0.630, HLD 0.699/0.704/0.710, ASI 0.669/0.669/0.655; no question-time bin shows a difference
- base, last 2 s only: 0.466 (EPM 0.545, HLD 0.274, ASI 0.547); MaLoW - base +0.193 [+0.157,+0.231], 147 vs 25
Reading: MaLoW's +19 points over the base model come from the trained LoRA branch, not from the history content: replacing the history with black frames or another video's history changes 1-2% of answers and no accuracy. Same pattern as StreamTTT-4B (OVO-EPM) and video-SALMONN S (ELViM). Not checked: the generated LoRA weights themselves (norm/difference across conditions); only answer accuracy under greedy decoding was measured.
Files: run_control.py, donor.py, ctrl*.slurm, base_*.slurm, analyze.py, results/full/<cond>/part*/, results/full_rows.json.

## Decomposition with no-vision controls (2026-10-19)
Added: base Qwen3.5-9B text only (--no-video), and MaLoW with history AND last 2 s replaced by black frames (no visual input at all; LoRA from black frames). Chance (mean 1/#options): EPM 0.275, HLD 0.276, ASI 0.255, all 0.27.
Accuracy all / EPM / HLD / ASI:
- base, text only: 0.379 / 0.404 / 0.301 / 0.426
- base, last 2 s: 0.466 / 0.545 / 0.274 / 0.547
- MaLoW, no visual input: 0.574 / 0.512 / 0.763 / 0.459
- MaLoW, black history + real last 2 s: 0.658 / 0.623 / 0.704 / 0.669
- MaLoW, original history: 0.659 / 0.630 / 0.699 / 0.669
Paper-style subtask means: 37.7, 45.6, 57.8, 66.5, 66.6.
Reading: text priors alone give +11 points over chance; the trained LoRA without any vision adds most of HLD (all HLD answers are 'Unable to answer'; MaLoW picks it even more often with no video, 0.763); the real last 2 s add EPM +0.11 and ASI +0.21 (MaLoW full - no-vision +0.086 [+0.044,+0.127]); the history content adds 0.00.
## MaLoW on LVBench (2026-10-19)
300 LVBench MCQ (4 per video, 75 videos), question at video end, OVO-format annotations with symlinked videos (prep_lvb.py), official MaLoW offline flags (766 history frames at most, so ~0.1-0.4 fps over 30-134 min). Remaining questions were run from a per-video frame cache (cache_frames.py; frames resized to <=262144 px before the processor) to cut CPU decoding: 35 s -> 3.2 s per question, GPU utilisation 2.7% -> 20%.
Accuracy (chance 0.25): text only 0.303; base Qwen3.5-9B last 2 s 0.357; MaLoW original history 0.383; black history 0.397; swapped history 0.393. orig-black -0.013 [-0.030,0.000] (1 vs 5); orig-swap -0.010 [-0.027,+0.003] (1 vs 4); same answer 97-98%. No evidence-distance bin or question type shows a positive history effect. Reference: Qwen3.5-9B with full context, uniform 768 frames, letter logits: 0.580 on the same 300 (different answer protocol).
Reading: on hour-long videos MaLoW's history content is again unused; MaLoW is only +0.03 over the last-2-s base model and far below full context.
