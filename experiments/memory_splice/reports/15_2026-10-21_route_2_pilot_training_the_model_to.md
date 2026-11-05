## Route 2 pilot: training the model to read merged tokens (lvb_rcache.py, lvb_reader.py, 2026-10-21, job 33594880)
Diagnostic first (kv_dist.py, 6 videos): real keys norm 23.8, question logit mean -1.02 / p99 6.34; plain group-mean keys norm 12.1, p99 2.28 (never attended);
trained merged keys (5a/5b) logit mean +4.3/+2.5, p99 13.6/11.8 (dominate the softmax); near-duplicate merges stay in distribution (p99 6.7-7.3) but merge only
<1% (cos>=0.9) or ~8% (cos>=0.8) of tokens. So merged keys were out of distribution, and in-distribution merging gives almost no compression.
Pilot: cache per video (window cache, raw 4096 later-use, 5b merged tokens of the other fold); teacher = full-KV A-D distribution; loss KL + 0.5 CE; 2 folds by video
(LVBench questions of the training fold are used for training). Readers: (a) separate gated branch per full-attention layer (own softmax over merged tokens,
zero-initialised gate, low-rank query/key adapters; original attention over window + raw untouched); (b) LoRA r16 on q/k/v/o of the 8 full-attention layers,
active only on question tokens, merged tokens in the same attention.
Results (results/lvb_reader_summary.csv; baseline base model raw 4096 0.469): base + merged in same attention 0.437 (-0.031); separate branch 0.462 (-0.006 n.s.),
with another video's merged tokens 0.470, merged only 0.391 (window only 0.386) -> the branch learned nothing content-specific. LoRA reader: raw + merged 0.491,
raw only 0.501 (+0.032 [+0.011,+0.052]) -> its gain comes from LoRA itself (likely answer-prior / question-style adaptation to LVBench; no window-only control
with the LoRA was run), and merged tokens still subtract ~0.01. Conclusion: pooled merged tokens carry no information the frozen or lightly adapted model can use.

Rerun (lvb_reader2, branch lr 1e-2, 12 epochs; LoRA window-only control added): separate branch gate opened to |tanh| 0.23 but raw + merged 0.469 (= base raw 0.469),
another video's merged tokens 0.475, merged only 0.380 -> branch still reads nothing content-specific from pooled tokens. LoRA reader (trained on the other fold's
LVBench questions): window only 0.400 (base 0.386, +0.014 = prior/style), raw 4096 only 0.506 (+0.038 [+0.019,+0.057] over base raw), raw + merged 0.480.
So the LoRA mostly learns to read the raw detail store better (+0.024 beyond its window-only gain); merged tokens still subtract.
