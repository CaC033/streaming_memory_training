## Beacon memory with swap-contrast training at scale (beacon_train.py --contrast, results/beacon2, 2026-10-22; job 33606224, 5.7 s/sample)
1200 NExT-QA splices, 1 epoch, pairs with hinge relu(0.2 + KL_own - KL_partner). Training log on unseen samples: gap partner-own KL ~0 for the first
600 samples, then 0.023 / 0.044 / 0.031; own KL 0.46 -> 0.375.
NExT-QA test (results/beacon2_nq_summary.csv): window 0.478, own beacons 0.482, another sample's beacons 0.483 (own - other -0.007 [-0.028,+0.014],
90% same answers), raw same count 0.575, raw 5% 0.633, raw 5% + beacons 0.637. KL to teacher: window 0.499, own 0.427, other 0.443, raw same count 0.318
-> content-specific part 0.016 of a 0.072 reduction (without the constraint 0.006).
LVBench (results/beacon2_lvb_summary.csv; raw 4096 0.469): + trained beacons 0.481 (+0.013 n.s.), + untrained 0.481, + another video's 0.476,
beacons only 0.390 (window 0.384), budget 4096 beacons + raw 0.452 (-0.016 n.s.; was -0.039 without the constraint).
Conclusion: the constraint gives content in the overfit regime and a small content-specific signal at scale, but 1200 single-question samples do not
make beacons generalise; they remain far below equal-count raw tokens (KL 0.427 vs 0.318).
