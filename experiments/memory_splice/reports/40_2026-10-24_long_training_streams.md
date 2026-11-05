## Long training streams (make_long.py -> data/long_train.json, 2026-10-24, CPU only)
1500 streams from NExT-QA train-split videos only (333 evidence videos, filler pool 687, no repeats inside a stream, no black frames):
pre-filler 1-5 min | evidence first half | 30-120 s interruption | evidence second half | post-filler 10-50 min | question at the end.
Total 36.9 min mean [13.8, 58.2]; question distance 30.8 min mean [10.1, 51.1]; 55 fillers per stream. ~98k visual tokens per stream at 1 fps / 16 s chunks.
Purpose: test whether the short (~6 min) training horizon is why trained memories carry no usable content and do not transfer to LVBench.
