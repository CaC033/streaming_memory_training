# ovo-134 — QA pilot for pooling KV scores at eviction

Qwen3.5-2B answered all questions on the three shortest LVBench videos. The same per-video job evaluated per-token ranking, similarity pooling at eviction, and random pooling. It shared vision features, prompt and option order, with 2 fps, a 1,024-entry recent window, and 49,152 KV positions summed over six full-attention layers. All arms used 96 MiB of BF16 keys and values at video end. Only the first three layers held old entries. The random arm matched pair count and adjacent-chunk distance at each eviction in its own evolving cache.

## Results

| Video | Questions | Per-token baseline | Similarity pooling | Random pooling |
|---|---:|---:|---:|---:|
| `2sriHX3PbXw` | 16 | 10 | 10 | 10 |
| `gbDR39yIs3Y` | 15 | 8 | 8 | 7 |
| `iA_69g87Ilw` | 14 | 8 | 8 | 8 |
| **Total** | **45** | **26 (57.8%)** | **26 (57.8%)** | **25 (55.6%)** |

Similarity pooling changed 0 of 45 final predictions relative to the baseline. Random pooling changed 3 predictions, with 0 wrong-to-right and 1 right-to-wrong flip. Similarity-based selection changed 18,728 of 30,468 layer/head eviction decisions against the per-token choice on its own live cache. All arms had identical recorded KV position counts by layer. The three-shortest-video pilot measures no QA improvement from applying similarity pooling at eviction. Longer videos, the earlier timing variant, and full-set accuracy remain unmeasured.

## Run and verification

GCP `kv-grouping-smoke-a100` (A100 40 GB). The smoke checks matched all option scores when no pairs qualified and exercised nonempty pooling at equal budget. The input layout change retained native Conv3d. A 3,584-patch LVBench projection sample matched the PyTorch 2.10 reference bit for bit with PyTorch 2.9 and channels-last input. All three QA arms used that same layout. The linear projection trial was excluded after exceeding the smoke logit tolerance. The timed QA arms consumed 1.02 GPU hours, excluding feature preparation and setup. Raw outputs and logs are in `results/r134/`. The launch log used the provisional number 131 before the identifier was reconciled with the shared ledger.
