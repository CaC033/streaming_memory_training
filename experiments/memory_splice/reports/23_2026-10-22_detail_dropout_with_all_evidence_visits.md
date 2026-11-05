## Detail dropout with ALL evidence visits (c6, 2026-10-22)
Training c6_sem / c6_time (train_c4.py --drop_ev 0.5, all_ev_chunks), 800 interrupted splices, init r_cosine; eval results/c6ev_{base_exact,c6_sem,c6_time} (interrupt_test 300 q x 3 asks); results/c6ev_an.txt, c6ev_summary.csv.
- Removing all evidence chunks' raw tokens from raw 512 costs 0.090 / 0.099 / 0.112 (base / sem / time); raw 512 keeps on average 131 evidence tokens.
- memory + raw 512 without evidence details minus raw 512 without: base +0.018 [-0.013, +0.049]; c6_sem +0.034 [+0.004, +0.067]; c6_time +0.049 [+0.019, +0.082]. raw 1024: +0.032 / +0.036 / +0.045.
- own minus other-video memory (raw without evidence): +0.005 / +0.015 [-0.005, +0.033] / +0.023 [+0.003, +0.042].
- with details present memory adds nothing (-0.004 / +0.001 / -0.011). Memory alone minus window +0.047 / +0.049 / +0.053.
- trained minus untrained (memory + raw without evidence): sem +0.009, time +0.021 (n.s.); semantic minus fixed-time -0.011 [-0.030, +0.007].
- Conclusion: the general memory carries video-specific evidence content that is used when details are lost (recovers ~35-45% of the loss); detail-dropout training strengthens it modestly; semantic units are not better than fixed-time units here. Other-video accuracy 0.5758 identical in all three runs is coincidental (0/884 identical logits).
