## Accuracy (LVBench, 1114 questions, 76 videos)

| condition | accuracy | n | mean prompt tokens |
|---|---|---|---|
| window only (4K visual tokens) | 0.386 | 1114 | |
| our KV store: later-use 5% + window | 0.494 | 1114 | |
| full KV (all visual tokens) | 0.597 | 1114 | |
| question only (no video) | 0.277 | 1114 | |
| all descriptions, no budget | 0.460 | 1114 | 95073 |
| managed memory, no budget | 0.399 | 1114 | 15447 |
| descriptions only, coverage eviction, 8192 | 0.391 | 1114 | 8187 |
| managed, least recently updated, 8192 | 0.382 | 1114 | 7476 |
| managed, random, 8192 | 0.386 | 1114 | 7480 |
| managed, coverage, 8192 | 0.375 | 1114 | 7478 |
| managed, similarity EMA, 8192 | 0.373 | 1114 | 7479 |
| managed, step4 frozen, 8192 | 0.375 | 1114 | 7474 |
| managed, step4 trained, 8192 | 0.381 | 1114 | 7473 |
| descriptions only, coverage eviction, 2048 | 0.327 | 1114 | 2045 |
| managed, least recently updated, 2048 | 0.339 | 1114 | 2030 |
| managed, random, 2048 | 0.342 | 1114 | 2031 |
| managed, coverage, 2048 | 0.346 | 1114 | 2035 |
| (check) single forward, managed, coverage, 2048 | 0.343 | 1114 | |
| managed, similarity EMA, 2048 | 0.329 | 1114 | 2033 |
| managed, step4 frozen, 2048 | 0.332 | 1114 | 2034 |
| managed, step4 trained, 2048 | 0.333 | 1114 | 2031 |

## Paired differences (bootstrap over videos, 95% CI); best 8k text condition = descriptions only, coverage eviction, 8192

| A | B | A minus B | 95% CI | n |
|---|---|---|---|---|
| descriptions only, coverage eviction, 8192 | our KV store: later-use 5% + window | -0.102 | [-0.137, -0.068] | 1114 |
| descriptions only, coverage eviction, 8192 | full KV (all visual tokens) | -0.206 | [-0.241, -0.171] | 1114 |
| descriptions only, coverage eviction, 8192 | window only (4K visual tokens) | +0.005 | [-0.031, +0.043] | 1114 |
| all descriptions, no budget | full KV (all visual tokens) | -0.137 | [-0.171, -0.105] | 1114 |
| managed memory, no budget | full KV (all visual tokens) | -0.197 | [-0.236, -0.161] | 1114 |
| managed memory, no budget | all descriptions, no budget | -0.060 | [-0.086, -0.033] | 1114 |
| managed, step4 trained, 8192 | managed, step4 frozen, 8192 | +0.005 | [-0.011, +0.022] | 1114 |
| managed, step4 trained, 8192 | managed, similarity EMA, 8192 | +0.008 | [-0.006, +0.023] | 1114 |
| managed, step4 trained, 8192 | managed, coverage, 8192 | +0.005 | [-0.010, +0.022] | 1114 |
| managed, step4 trained, 8192 | managed, random, 8192 | -0.005 | [-0.021, +0.011] | 1114 |
| managed, coverage, 8192 | descriptions only, coverage eviction, 8192 | -0.016 | [-0.043, +0.011] | 1114 |
| managed, coverage, 8192 | managed memory, no budget | -0.024 | [-0.044, -0.007] | 1114 |
| managed, step4 trained, 2048 | managed, step4 frozen, 2048 | +0.001 | [-0.022, +0.024] | 1114 |
| managed, step4 trained, 2048 | managed, similarity EMA, 2048 | +0.004 | [-0.016, +0.026] | 1114 |
| managed, step4 trained, 2048 | managed, coverage, 2048 | -0.013 | [-0.035, +0.007] | 1114 |
| managed, step4 trained, 2048 | managed, random, 2048 | -0.009 | [-0.029, +0.010] | 1114 |
| managed, coverage, 2048 | descriptions only, coverage eviction, 2048 | +0.020 | [-0.008, +0.047] | 1114 |
| managed, coverage, 2048 | managed memory, no budget | -0.053 | [-0.083, -0.024] | 1114 |

Check: cached prefix vs single forward, same predicted letter on 0.980 of questions (managed, coverage, 2048).

## By question type

| type | n | full KV (all visual tokens) | our KV store: later-use 5% + window | all descriptions, no budget | managed memory, no budget | descriptions only, coverage eviction, 8192 | managed, step4 trained, 8192 | managed, step4 frozen, 8192 |
|---|---|---|---|---|---|---|---|---|
| entity recognition | 469 | 0.591 | 0.467 | 0.441 | 0.365 | 0.352 | 0.337 | 0.343 |
| event understanding | 448 | 0.562 | 0.455 | 0.458 | 0.406 | 0.375 | 0.379 | 0.366 |
| key information retrieval | 222 | 0.653 | 0.581 | 0.523 | 0.446 | 0.410 | 0.405 | 0.401 |
| reasoning | 150 | 0.607 | 0.540 | 0.433 | 0.400 | 0.440 | 0.387 | 0.373 |
| summarization | 41 | 0.488 | 0.390 | 0.415 | 0.341 | 0.390 | 0.341 | 0.341 |
| temporal grounding | 158 | 0.614 | 0.468 | 0.424 | 0.342 | 0.386 | 0.348 | 0.304 |

## Step 4 diagnostics (mean over videos)

| head | budget | cos(predicted, next window) | cos(current, next) copy baseline | reuse AUC | items | 
|---|---|---|---|---|---|
| step4 frozen | 8192 | 0.801 | 0.766 | 0.845 | 107 |
| step4 trained | 8192 | 0.797 | 0.766 | 0.929 | 107 |
| step4 frozen | 2048 | 0.799 | 0.766 | 0.811 | 29 |
| step4 trained | 2048 | 0.794 | 0.766 | 0.911 | 28 |

Operation counts: MERGE 78491, ADD 16840, SUPERSEDE 1485, NOOP 22
