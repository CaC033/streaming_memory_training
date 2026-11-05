## memc4: bounded segment units + raw details, trained with raw present + other-video contrast (2026-10-22)
Runs (800 interrupted-splice samples each, init r_cosine, K=4, m=16, raw cap 512 during training): c4_sem_exact, c4_time_exact (fixed-time units covering the whole video), c4_single_exact, c4_sem_avg; baselines base_exact / base_avg = r_cosine untrained in the new setting. Eval interrupt_test 300 q x 3 asks; results/c4ev_<run>, results/c4ev_an.txt, results/c4ev_summary.csv.
- memory + raw 512 (balanced by segment) minus raw 512 (balanced by chunk): sem_exact -0.002, time -0.012, single +0.009, sem_avg +0.003 (all CIs include 0). raw 1024: -0.001 / -0.003 / +0.004 / -0.009.
- own minus other-video memory (with raw 512): -0.003 / -0.002 / +0.005 / +0.000 -> memory carries no video-specific content once raw details are present, despite the contrast term (training KL own vs other differed by only ~0.01).
- memory alone minus window: +0.055 / +0.060 / +0.013 / +0.054. Semantic vs fixed-time units: -0.002 [-0.020, +0.016] (memory), +0.003 (with raw). Semantic vs single +0.041. Exact vs average merge: -0.001.
- Earlier semantic > keep-last-4 (+0.041) is explained by coverage of the whole video, not by semantic grouping: fixed-time units with the same coverage match it.
- Balancing raw budget by segment vs by chunk: -0.012 / -0.016 (n.s.).
