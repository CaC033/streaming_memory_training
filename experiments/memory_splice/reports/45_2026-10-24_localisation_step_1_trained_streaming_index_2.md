## Localisation step 1: trained streaming index, 2 folds by video (loc_train.py, CPU job 33750974, results/loc/trained_ranks.jsonl, results/loc_train_summary.txt; 2026-10-24)
Two-tower index on cached chunk hidden states (lab2: mean and max over frame pairs at layer inputs 8/23/27/31, L2-normalised) and question-text states (qbank); score = b0*cos(L31 mean) + <Uq, Vx>, rank 64, V zero-init; AdamW 1e-3 / wd 1e-2, 30 epochs, dropout 0.1 (pre-registered, no tuning). Train on one fold's questions (same-video negatives = all other evicted chunks), test on the other fold; 974 lvb_fact questions.
| Index | hit@1 | hit@3 | hit@12 | cover@12 |
|---|---|---|---|---|
| untrained L31 mean | 0.065 | 0.155 | 0.356 | 0.222 |
| trained, evidence labels (InfoNCE) | 0.060 | 0.120 | 0.300 | 0.184 |
| trained, distilled from yes/no probe | 0.092 | 0.177 | 0.357 | 0.214 |
| trained, both | 0.072 | 0.161 | 0.357 | 0.221 |
| yes/no probe (reference) | 0.189 | 0.320 | 0.528 | 0.324 |
hit@3 vs untrained: evidence -0.035 [-0.064,-0.005]; probe-distilled +0.022 [-0.006,+0.051]; both +0.006. vs probe: -0.144 to -0.200.
Final training losses: evidence 0.13/0.23 (start ~4.2) -> memorises ~550 training questions; probe 0.35/0.27.
Pre-registered bar hit@3 >= 0.29: FAILED for all variants. With the NExT-QA-trained segment label (LVBench recall@3 0.054, Overnight run 2026-10-21), this is the second failure of a cheap question-independent index -> stop this direction.
Reading: separately pooled chunk states and question-text states do not carry the question-frame interaction that the probe gets by reading the question and the frames together inside the model.
