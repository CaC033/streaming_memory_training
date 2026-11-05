## Beacon overfit check (beacon_overfit.py, 2026-10-21; jobs 33604064 original loss, 33604072 with swap-contrast constraint)
32 training splices with the largest KL(teacher || window only) (1.058 vs pool 0.436), 12 epochs, evaluated on the SAME samples.
Contrast constraint: samples in pairs; loss += relu(0.2 + KL(own memory) - KL(partner's memory)), gradients through both memories.
Epoch 12: original loss KL own 0.066 vs partner 0.165, teacher agreement 0.844 vs 0.875, same answer 84% -> mostly content-independent fitting
(any memory lets the LoRA/beacons push each training question toward its teacher answer). Contrast: KL own 0.068 vs partner 0.559, agreement
0.875 vs 0.688, same answer 69% -> beacons store sample-specific content when the content-free shortcut is blocked.
Attention mass of the answer position on beacon tokens ~0.15-0.23 from the start (the reader does attend to them).
Next: full contrastive training on 1200 samples (beacon_train.py --contrast, results/beacon2), held-out NExT-QA and LVBench (budget-matched).
