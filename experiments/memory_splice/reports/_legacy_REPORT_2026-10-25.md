

## Option B: LoRA on Qwen3.5-9B Gated DeltaNet layers, trained with delayed recall (eval 2026-10-19)
Checkpoints: runs/b_mem (real evidence, 1200 samples, post-evidence filler <=240 s), runs/b_black (identical but evidence frames blacked during training).
Eval: splice_test.json, 300 NExT-QA test questions, 16 s chunks (712 tok), windows 2048/4096/8192 (= 2/5/11 chunks kept), distances 0-480 s.
Result dirs: results/{base,mem_real,mem_blackev,blackmodel_real}. Analysis: analyze_b.py -> results/optionB_compare.csv, results/optionB_fully_evicted.json.
Note: the ev_in flag = ALL evidence chunks in window; ev_in==0 includes partial eviction. "Fully evicted" positions identified exactly as those where the
window-only (state cleared) logits are identical between real-evidence and black-evidence runs of the same model (sanity: difference 0.000).

Fully evicted positions, all 300 questions (accuracy):
| window | trained: state kept | trained: state cleared | trained: full KV | trained, evidence blacked: kept | black-trained control: kept / cleared | untrained: kept / cleared / full |
| 2048 | 0.563 | 0.489 | 0.682 | 0.512 | 0.516 / 0.482 | not run |
| 4096 | 0.582 | 0.502 | 0.680 | 0.519 | 0.511 / 0.500 | 0.489 / 0.450 / 0.705 |
| 8192 | 0.562 | 0.506 | 0.672 | 0.527 | 0.508 / 0.501 | 0.445 / 0.436 / 0.691 |
Paired differences (question-cluster bootstrap 95% CI), 4096: trained kept-cleared +0.081 [+0.046,+0.117]; trained real-black evidence +0.064 [+0.040,+0.092];
trained vs black-trained control +0.071 [+0.036,+0.107]; control kept-cleared +0.011 [-0.014,+0.035]; untrained kept-cleared +0.039 [+0.010,+0.069].
2048: kept-cleared +0.074 [+0.035,+0.112], control +0.033 [+0.010,+0.058]. 8192: +0.056 [+0.023,+0.091], control +0.007.
Filtered subset (116 q: untrained text-only wrong and evidence-only right), 4096: kept 0.466 vs cleared 0.406 vs full 0.739; +0.060 [+0.004,+0.122];
real-black +0.072 [+0.032,+0.119]; vs control +0.076 [+0.016,+0.142].
Side effects: text-only accuracy 0.423 (untrained) -> 0.483 (trained) / 0.473 (control): answer prior learned from NExT-QA train; full-KV accuracy 0.705 -> 0.680.
Conclusion: delayed-recall training makes the native recurrent state carry evicted evidence (three controls agree), but recovers only ~45% of the
cleared-to-full gap on all questions (0.502 -> 0.582 vs 0.680) and ~18% on the filtered subset (0.406 -> 0.466 vs 0.739). Feasibility only; motivates option C.

Correction (paired test over all positions): full-KV trained-untrained -0.016 [-0.057,+0.025] (n.s.); evidence-only +0.003 [-0.043,+0.047];
black-trained control full-KV -0.046 [-0.091,+0.002]; text-only trained-untrained +0.060 [+0.017,+0.107]. The 0.705->0.680 above was on fully-evicted
positions only; no significant loss of full-KV ability. Only the NExT-QA answer prior is a real side effect.


## Option C step 1: training-free check of the memory write rule (2026-10-20)
Segment key = mean over visual tokens of Qwen3.5-9B hidden states (layers 0..32; layer 0 = vision encoder output), each segment encoded alone, centred on train mean.
Scripts: seg_embed.py / bf_embed.py (embeddings -> results/segemb, results/segemb_bf), seg_rule.py / bf_rule.py (simulation), bf_resid.py.
Rules: (a) compare with memory items: cosine to item key (running sum of members) >= threshold -> merge, else new item; (b) compare with previous segment only.
Thresholds tuned on train split (NExT-QA train videos; Breakfast P03-P08), reported on test (NExT-QA test videos; Breakfast P09-P15). Layer 0 reported (fixed, not test-selected).
| test | segment | pair AUC | previous-segment rule ARI | memory rule ARI | returns merged correctly |
| NExT-QA, 6 different videos each split in 2 visits, interleaved | 16 s | 0.997 | 0.416 | 0.946 | 0.95 |
| NExT-QA same | 8 s | 0.994 | 0.512 | 0.958 | 0.96 |
| Breakfast, 4 dishes of same person/kitchen interleaved | 16 s | 0.854 | 0.401 | 0.654 | 0.86 |
| Breakfast same | 8 s | 0.832 | 0.261 | 0.420 | 0.89 |
| Breakfast same | 4 s | 0.785 | 0.171 | 0.406 | 0.68 |
| Breakfast, actions within one video (same vs different action, non-adjacent) | 16/8/4 s | 0.54/0.56/0.55 | <=0.26 | <=0.21 | - |
Removing scene (global, per-video, or running mean) leaves action AUC 0.48-0.55.
Conclusions: comparing with memory items (not the previous segment) is clearly better whenever content returns; the untrained mean-pooled key encodes scene/video identity,
not events within a scene; shorter segments make the untrained key worse. => route items by scene key, keep event detail as token content inside the item
(token-level novelty for merge), or learn the key. Mean pooling of hidden states is not an event representation.


## Option C step 1b: token-level rule ('share of new-segment tokens explained by an item's tokens') vs cosine of means (2026-10-20)
Breakfast, tokens centred with NExT-QA token mean, item = union of member-segment tokens; token explained if max cosine to item tokens >= cut (or mean of max).
Thresholds tuned on P03-P08, reported on P09-P15 (200 streams of 4 same-person dishes, each in 2 interleaved visits). Script bf_tok.py (GPU) + bf_tokrule.py.
Interleaved dishes ARI (layer 0 = vision output): 16 s: previous-segment 0.386, items+cosine 0.672, items+tokens 0.770; 8 s: 0.301 / 0.550 / 0.695; 4 s: 0.247 / 0.498 / 0.411.
Layer 16: 16 s 0.356 / 0.422 / 0.703; 8 s 0.272 / 0.311 / 0.401. Pair AUC same vs other dish (16 s, layer 0): token 0.93 vs mean cosine ~0.85.
Actions within one video: token rule AUC 0.50-0.56 (same as mean cosine); ARI <= 0.21 for every rule. Frozen features at 1 fps / 320x240 do not separate actions in the same scene.
Conclusion: token-level comparison improves activity/scene-level matching at 8-16 s; event-level decisions cannot be made training-free -> learned routing (step 2).


## Option C step 2: minimal trainable memory branch (2026-10-20)
Code: memc.py, train_c.py, eval_c.py, analyze_c.py. Backbone frozen; 16 s chunks; 4096-token window (whole chunks); native DeltaNet state carried.
Writer: each evicted chunk -> per full-attention layer 16 learned queries attend over the layer-input hidden states -> 16 memory tokens (+ zero-init low-rank residual);
routing: centred key (EMA mean) projected to 256-d, scores tau*cos (tau 10) vs learned 'new item' bias (init 6), argmax at both train and test, prob multiplies update;
merge: per-slot content gate; K=16 items; readout: tokens -> frozen k_proj/k_norm/RoPE(at chunk end position) and v_proj*vgate (init 1), prepended to window KV.
Losses: CE + KL(full-KV teacher letters) + (1-cos) final hidden vs teacher + hinge(margin 0.1, CE(memory cleared) - CE(memory)). Same 1200 samples as option B; lr 3e-4 (matrices) / 1e-2 (scalars).
Trainable 13.9M params; ~4.2 s/sample; 24 GB. Runs: runs/c_mem, runs/c_black (evidence blacked in training).
Eval NExT-QA splice test (300 q), fully evicted positions (n=615; identified by identical window-only logits real vs black evidence):
memory 0.551, memory cleared 0.481, window only 0.439, full KV 0.712, same model blacked evidence 0.459, black-trained control 0.489 (cleared 0.475), option B 0.582, untrained 0.485.
memory - cleared +0.070 [+0.037,+0.103]; real - blacked evidence +0.093 [+0.058,+0.129]; trained - control +0.062 [+0.029,+0.097]; control memory - cleared +0.015 [-0.007,+0.036];
C - option B -0.031 [-0.088,+0.026].
Filtered memory-dependent subset (116 q, n=249): memory 0.518, cleared 0.402, full 0.827, option B 0.478; memory - cleared +0.116 [+0.052,+0.185]; real - blacked +0.137; vs control +0.120; C - B +0.040 [-0.045,+0.128].
By distance (all q): memory 0.757 0.733 0.680 0.587 0.540 0.523; cleared 0.747 0.730 0.670 0.527 0.470 0.487; option B 0.730 0.703 0.643 0.580 0.590 0.570.
Writes per question: merge 23.1, new 11.1, replace 0 (16-item cap never reached).
Notes: backbone unchanged, so no answer-prior shift (option B text-only +0.06) and full-KV ability unchanged by construction.


## Option C routing checks before full training (2026-10-20)
Check 1 (data stresses routing), interrupted-evidence splices, K=4, positions >= 120 s after evidence (n=899; the earlier 'identical window-only logits'
criterion is invalid across GPU types: only 125/899 identical): fixed cosine merge 0.593, learned routing v1 0.586, single item 0.561, keep last 4 0.552,
no memory 0.549, window only 0.496, full KV 0.747. cosine - keep last 4 +0.041 [+0.013,+0.070]; learned v1 - cosine -0.007 (n.s.); learned - blacked +0.042.
Re-analysis of option C v1 / B on normal splices with the distance criterion: C memory - cleared +0.056 [+0.024,+0.088]; real - blacked +0.082; vs control +0.051;
memory-dependent subset C - B +0.080 [+0.003,+0.158].
Check 3 (gradient, memc3.py Writer3 fast-weight items, 30 samples): fixed 'new'=1 -> everything merged into one item, posterior entropy 0.002,
routing grad ~1e-4 vs projections ~6; background-relative error with sigma 0.02 -> routing grad 6e-2 but drifts to always new+replace (FIFO-like) within 30 updates.
Reconstruction loss (next 2 chunks' queries vs evicted raw KV) is an effective signal: with it CE memory 1.03 vs cleared 1.31; without it memory 1.50 vs cleared 1.25 (memory hurts).
Its recency bias likely pushes routing to FIFO.
Check 2 (training-free, Breakfast, bf_err2.py + bf_off.py on cached features results/bf_err2/feats.pt): pair AUC same vs other dish (16 s, layer 0): ridge reconstruction 0.917,
sparse expanded keys 0.921, next-frame 0.880, next-frame sparse 0.899 (cosine ~0.85). But as an online merge/new rule against a fixed 'new' error or a background reference,
dense / sparse reconstruction collapse to 1 item or 1 item per segment. Interleaved dishes ARI: cosine 0.647 (L0) / 0.524 (L16); next-frame + sparse keys 0.331 (L0) / 0.675 (L16);
8 s: cosine 0.517 vs best error rule 0.099. Actions within a video: no rule above 0.22.
Conclusion: error-based routing does not reliably beat cosine without training; linear k->v autoassociation is content-agnostic and item size confounds errors.
NOTE: SBATCH --time lines placed after an 'export' were ignored (default 10 min) for be/be2/bo jobs; fixed by moving them into the header.


## Detail retention check: which evicted evidence tokens to keep as raw KV (2026-10-20, tsel.py, analyze_tsel.py)
NExT-QA splice test 300 q, 4K window (native state carried), questions at 240 and 480 s after evidence (fully evicted). Kept a fraction of the evidence
chunks' raw KV (original RoPE positions) prepended to the window. NOTE: selection is within the known evidence chunks only (budget allocation across
segments not tested). Accuracy (all / memory-dependent 116 q): none 0.480 / 0.379; all evidence KV 0.742 / 0.871; full KV 0.700 / 0.793.
5%: random 0.587 / 0.595; uniform 0.590; novelty 0.592; later use (attention from later chunks while in window, H2O-style) 0.643 / 0.677 (+0.057 [+0.020,+0.095] vs random);
coverage (k-center) 0.560; question-aware upper bound 0.730 / 0.853 (+0.143 vs random). Attention recall of teacher question attention: random 0.05, later use 0.19, upper bound 0.40.
10%: random 0.643, later use 0.670, upper bound 0.733. 25%: random 0.667, later use 0.698, upper bound 0.738.
Conclusions: raw KV of even 5% of evidence tokens recovers ~40% of the none->all gap; among question-agnostic rules only later use beats random; novelty/coverage/uniform ~ random;
large headroom for a learned selector (upper bound +0.14 at 5%).


## Window-level summary check: KV of a text summary prompt after each chunk, training-free (2026-10-20, gist.py, analyze_gist.py)
Prompt ' In summary, this part of the video shows' (9 tokens) inserted after every 16 s chunk (positions shifted), same stream for all conditions; 4K window, q at 240/480 s.
Mean counts: evidence 2486 visual / 31 summary tokens; all evicted 18447 visual / 231 summary tokens (25.7 chunks).
Accuracy all / memory-dependent: none 0.475 / 0.418; evidence summary tokens 0.475 / 0.431; evidence random visual same count 0.492 / 0.457; evidence random 5% 0.552 / 0.582;
all evidence tokens 0.700 / 0.841; all evicted summary 0.458 / 0.435; all evicted random visual same count (231) 0.505 / 0.487; all evicted later-use same count 0.518 / 0.543; full KV 0.645 / 0.763.
Summary vs none +0.000; all-evicted summary vs random same count -0.047 [-0.073,-0.020]; later-use vs random +0.013 (all) / +0.056 [+0.000,+0.112] (memory-dependent);
random (unknown evidence, 1.25% of evicted tokens) vs none +0.030 [+0.010,+0.052] / +0.069.
Note: inserting the prompt after every chunk lowers full-KV accuracy (0.645 vs 0.700 without prompts).
Conclusion: without training, the LLM does not put a window's content into the KV of trailing summary tokens; window-level summary tokens need training (gist / beacon style).


## Two-stage read check, training-free (2026-10-20, landmark.py, analyze_landmark.py)
Store: every evicted chunk keeps 5% of its raw visual KV chosen by later-use attention (question-agnostic), plus one landmark (mean key) per chunk.
NExT-QA splice test, 4K window, q at 240/480 s. Mean 25.7 evicted chunks, 924 stored tokens; two-stage reads top-3 chunks (107 tokens).
Stage-1 evidence recall in top-3: landmark 0.256, exact scoring with all keys 0.337 (random ~0.12).
Accuracy all / memory-dependent: none 0.477 / 0.379; one stage, all stored (924 tokens) 0.648 / 0.711; one stage, same read budget (107) 0.523 / 0.491;
two stage landmark 0.553 / 0.543; two stage exact 0.587 / 0.586; two stage true evidence chunks 0.655 / 0.711; two stage landmark reading all tokens of chosen chunks 0.643 / 0.681.
two stage landmark - one stage same budget +0.030 [-0.005,+0.062]; all stored - none +0.172 [+0.125,+0.217] (+0.332 memory-dependent).
Key point: a training-free store of 5% raw tokens per evicted chunk (later-use selection, question-agnostic, read all) recovers ~3/4 of the none->full-KV gap
(full KV ~0.70 in tsel), beating option B (0.580) and option C v1 (0.550). This is an H2O-style eviction baseline that any trained memory must beat.
Two-stage reading only matters when the store is too large to read; training-free landmarks pick evidence chunks poorly.

## LVBench: training-free raw-token store at hour scale (lvb_store.py, 2026-10-20)
Setup: 76 LVBench videos (1114 MCQ; median ~61 min, max 2.2 h), whole video streamed at 1 fps, 16 s chunks, 320x240, 4K window with native DeltaNet state; all questions asked at the end; scored on A-D letter logits. Stored tokens are added on top of the 4K window. Mean full KV 182,781 tokens per video. Jobs 33509097-106 (part5 failed: video id starting with '-' parsed as a flag; rerun as 33511396/33511397 with --videos=).
Accuracy (all 1114): window only 0.386; later-use 1% (1727 tokens) 0.433; 2% (3637) 0.455; 5% (8880) 0.494; random 5% 0.474; full KV 0.597.
Paired differences, bootstrap over videos (lvb_vboot.py): later-use 5% - window +0.108 [+0.074, +0.142]; 2% +0.069 [+0.037, +0.104]; 1% +0.047 [+0.014, +0.078]; later-use 5% - random 5% +0.020 [+0.000, +0.041]; full - window +0.211 [+0.168, +0.256]; full - later-use 5% +0.103 [+0.072, +0.135]. Evidence >= 10 min before end (n=927): later-use 5% - window +0.111; full - later-use 5% +0.108.
By type: largest store gains on key information retrieval (0.414 -> 0.581), entity recognition, reasoning, temporal grounding; summarization gets none (0.463 -> 0.390, n=41).
Conclusions: (1) at hour scale a 5% store recovers ~half of the window-to-full gap (vs ~3/4 on NExT-QA splices); (2) at a total budget comparable to the window (2%, ~3.6K tokens) only ~1/3; (3) the later-use advantage over random shrinks to +0.020 (was +0.057 on NExT-QA): question-agnostic selection saturates on long videos; (4) distance buckets are confounded with video length (10-30 min bucket gains less than >30 min).

## Residual (predictive-coding) selection within evidence (tsel_res.py, 2026-10-20)
Proxy gist = top 4 or 16 principal components of each evidence chunk's layer-3-input token states; score = residual norm. NExT-QA splices, 300 questions x 2 distances, 4K window, evidence evicted.
5%: random 0.587; later use 0.645 (+0.058 [+0.023, +0.093]); residual after 4 comps 0.552 (-0.035); after 16 comps 0.513 (-0.073 [-0.107, -0.037]); question-aware bound 0.730. 10%: random 0.643; later use 0.667; residual 4 0.590; residual 16 0.547; bound 0.733.
Memory-dependent subset 5%: residual 16 0.440 vs random 0.595 (-0.155).
Attention recall of residual = random (~0.05 at 5%); median rank correlation with question attention: later use 0.47, residual 4 -0.03, residual 16 0.07.
Conclusion: tokens a low-rank chunk summary cannot reconstruct are outliers, not what questions read; storing them is worse than random. The predictive-coding rule in this form is rejected. Caveat: PCA is a crude proxy for a trained gist; a trained gist's residual is untested.

## Breakfast: segmenting by the model's summary-token states vs mean visual states (bf_sum.py, 2026-10-20, job 33513700)
Each chunk encoded alone (1 fps, 320x240) with the prompt "In summary, this part of the video shows" after the video; features at layers 8/16/24/32: mean visual-token state, last summary-token state, mean summary-token state; reference only: answer-position state after "What is the person doing?" (action-specific prompt). Centred by training-person mean (P03-P08), tested on P09-P15. Online rule = compare with every existing segment, merge if cosine >= threshold tuned on training persons.
16 s chunks (329 test chunks with one clear action): same action vs different within one video AUC: visual mean 0.515-0.530; summary last L8 0.686, summary mean L8 0.689; question reference L16 0.684. Across kitchens: summary last L16 0.681; question reference L32 0.742; visual mean <= 0.600. Action change between consecutive chunks: summary 0.668 (L16) vs visual 0.531-0.557. Online action segmentation ARI: summary last L8 0.320 vs visual mean best 0.235 (true 4.0 actions per video). Dish level: visual mean is as good or better (same dish within kitchen AUC 0.841 at L8; interleaved dishes ARI 0.639 vs summary best 0.527).
8 s / 4 s chunks: action AUC of summary falls to ~0.66 / ~0.62; online ARI collapses for all features (<= 0.15 / <= 0.08); consecutive-chunk change detection near chance.
Conclusion: untrained summary tokens carry action information that mean visual states lack (AUC ~0.69 vs ~0.52), best at layer 8; visual mean is the better scene/dish signal. Absolute action segmentation is still weak (ARI 0.32 at 16 s). Caveat: chunks encoded in isolation, no streaming context.

## Segment-label module, small-scale training (lab_cache.py, lab_train.py, 2026-10-20/21; jobs 33516601-623 cache, 33516656 train)
Features: per 16 s chunk, layer-8 visual token states (output of layer 7 normalised by layer 8 input norm) or ViT output (layer 0), mean-pooled in groups of 8 tokens (80 per chunk). Splice/LVBench chunks come from the real streaming loop (4K window, native state); Breakfast chunks encoded alone with the summary prompt. Questions encoded alone (layer 8).
Module: LayerNorm -> 4096->512 -> 4 learned attention-pooling queries -> 256-d label (same structure for question encoder). 2000 steps AdamW 3e-4.
Losses: temporal contrast on Breakfast P03-P08 (next chunk positive); relational distillation from summary-token state; question alignment on 400 splice training streams (each chunk positive for all NExT-QA questions of the video it covers >= 50%; 23,944 items, 687 videos, no overlap with test evidence videos).
Breakfast (held-out P09-P15), online action ARI / interleaved-dish ARI: visual mean L8 untrained 0.165/0.658; summary token untrained 0.290/0.498; temporal 0.197/0.186; temporal+distill 0.261/0.516; question-only 0.095/0.634; joint 0.075/0.375. No trained variant beats the untrained summary token on actions, and all lose dish separation except question-only.
Evidence finding, splice test, same 600 positions and top-3 metric as landmark.py (landmark 0.256, exact attention 0.337): untrained cosine(mean layer-8 visual state of chunk, mean layer-8 state of question tokens) recall@3 0.486, @10 0.805 (random 0.129/0.430). Trained question L8 0.458 (-0.028 [-0.053,-0.001]); joint L8 0.453; layer-0 input worse (0.407-0.428).
LVBench transfer (1108 questions, candidates = evicted chunks, video bootstrap): untrained recall@3/10/30 0.133/0.259/0.408 vs random 0.015/0.048/0.145 (+0.118 [+0.094,+0.143] at @3). Trained question L8 0.057/0.144/0.290 (-0.115 at @10), joint lower: training on NExT-QA hurts transfer.
Diagnosis: (1) overfitting: final train losses temporal 0.002, joint question 0.061 on 400 streams / 6 Breakfast persons; (2) 'next chunk' temporal target learns local continuity and destroys dish identity; (3) bug: a question whose video covers a chunk at exactly 50% tied with another video had no positive (loss ~ 1e4/64 = 156 in logs), adding noise to question-only runs.
Conclusion: the untrained layer-8 mean is already a strong segment index (question-to-segment matching in the model's own layer-8 space), far above the earlier mean-key landmark. The previous two-stage failure was the landmark (full-attention keys vs question queries in context), not the idea of indexing. A trained label must start from this mean (residual, zero-initialised) and use much more data with a validation split.

## Overnight run 2026-10-21: fixed-budget store on LVBench, trained segment label and detail scorer (lvb_seg.py, lab2_cache.py, lab2_train.py, lvb_full.py, lab3_cache.py, lab3_train.py)
Setting for all LVBench QA: 76 videos / 1114 MCQ, whole video streamed (1 fps, 16 s chunks, 320x240), 4K window + native state, extra store FIXED at 4096 raw KV tokens (evict when full), questions at video end, video-bootstrap CIs; baseline = fixed chunks + later-use eviction.
A (untrained, results/lvb_seg_summary.csv): window 0.382; fixed later-use 0.467; random 0.448; full KV 0.601; question-aware 4096-token upper bound 0.573 (+0.106 [+0.079,+0.133]). Segment organisation by the untrained layer-8 index (thresholds 0.6/0.7/0.8; segment-balanced or global eviction; within-segment dedup at cos 0.9): all within +0.017 (best: segments 0.6, dedup, global later-use +0.017 [+0.002,+0.032]; dedup alone +0.013 n.s.). Index finds evidence segment in top 3 for 0.88/0.70/0.45 of questions (4.3/10.2/29.2 segments per video), but reading only top segments of a 5% store does not beat reading the whole 5% store (+0.025), and reading the TRUE evidence segments only adds +0.029-0.041 -> the bottleneck is which tokens of the evidence are kept, not finding the segment.
Stage 2/3 (500 NExT-QA splice streams, 400 train / 100 validation; results/lab2_summary): layer scan (untrained mean): deep layers best on both datasets (layer-31 input LVBench recall@3 0.185 vs layer-8 0.141). Trained label (zero-init residual on layer-8 mean, 9-layer input, question->evidence InfoNCE + co-evidence merge loss): NExT-QA recall@3 0.546 but LVBench 0.054; learned merge threshold 0.444 collapses LVBench to ~1 segment. Detail scorer predicting teacher question attention: held-out NExT-QA 5% teacher mass 0.322 vs later-use 0.235.
Stage 4 (results/lvb_full_summary.csv): NExT-QA-trained scorer hurts LVBench: 0.448 (-0.023 [-0.047,0.000]) without label, 0.433 (-0.039) with label.
Stage 4b (question-free long-horizon target; results/lab3_summary.csv, results/lvb_fut_summary.csv): target = full-KV teacher attention from all later chunks onto each evicted token (mean per later chunk), computed on LVBench videos without questions; 2 folds by video (train on one half, test on the other; transductive use of unlabeled test-domain video). Held-out teacher future mass @5%: later-use 0.172/0.177, NExT-QA scorer 0.13-0.14, new scorer 0.196/0.202 (no label) and 0.214/0.221 (with label). QA: new scorer without label 0.485 (+0.019 [+0.000,+0.038]); with label 0.472 (+0.006 n.s.); combined with segments <= +0.017 n.s.
Conclusions: (1) components trained on NExT-QA question attention do not transfer to hour-scale video; (2) a question-free long-horizon target trained on long videos transfers and gives a small gain; (3) segment structure (index-based segmentation, dedup, balanced eviction, segment reading) gives no reliable QA gain at a 4K total budget; (4) the remaining headroom is question-dependent (upper bound +0.106).
Stage 5 (per-segment fast weight distilled to the full-KV teacher) not run (time; GPU queue 5-7 h on preempt partitions overnight).
Spartan notes: overnight preempt queue estimates 5-7 h; deeplearn twins (cancel the pending copy when one starts) worked; deeplearn GPUs are 40 GB (OOM for full-cache attention unless done per head).

## Stage 5: coarse (merged) tokens per group as extra KV, LVBench (lvb_cdata.py, lvb_ctrain.py / lvb_ctrain2.py, lvb_coarse.py / lvb_coarse2.py, 2026-10-21)
Data: per video all evicted student KV; targets = full-KV-style attention of sampled chunk queries + question queries over all evicted tokens (output + log-mass). 2 folds by video.
5a (lvb_ctrain.py): 16 probes per group (fixed 8-chunk groups or untrained-index segments), softmax pooling (online-exact), loss = attention-output relative error + 0.1 log-mass. Held-out: rel. output error 0.37 -> 0.28 (fixed), log-mass error 9.2 -> 1.0. QA (results/lvb_coarse_summary.csv; baseline raw 4096 later-use 0.471): raw + coarse (fixed) 0.443 (-0.028 [-0.051,-0.005]); raw + coarse (segments) 0.471 (+0.000); raw + untrained coarse 0.476 (+0.004 n.s.); coarse only 0.368 (below window-only 0.383); budget-matched 0.442.
5b (lvb_ctrain2.py, per user: reconstruction as main loss so coarse tokens stay specific; probes per group = clip(n/100, 4, 64); detail tokens chosen by residual to the coarse set): held-out reconstruction 0.27 -> 0.25, attention rel. error 0.37 -> 0.21. QA (results/lvb_coarse2_summary.csv; baseline 0.478): coarse only 0.378 / 0.370; raw + coarse -0.038 / -0.024; budget 4096 coarse + raw(later-use) 0.430 (-0.048); coarse + raw(residual) 0.389; raw 4096 chosen by residual alone 0.400 (-0.077 vs later-use).
Conclusions: (1) merged tokens built by pooling K/V, even when trained to reproduce attention outputs and to reconstruct members, do not help the frozen model answer; appended to a raw store they hurt by 0.02-0.04, likely because their boosted mass draws attention from real tokens (the untrained, low-mass variant is neutral); (2) residual-to-coarse selection of detail tokens is again much worse than later-use (-0.077), consistent with the PCA-residual result: the tokens a summary cannot reconstruct are not the ones questions read; (3) the lab3 question-free future-use scorer (+0.019) remains the only trained component with a positive transfer on LVBench.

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

## Beacon memory, step 1 (beacon_core.py, beacon_train.py, beacon_eval_nq.py, beacon_eval_lvb.py, 2026-10-21; train job 33599032)
Design: after each 16 s chunk, 8 learnable beacon tokens (init = last 8 tokens of the summary prompt) read the current context in a separate
forward with LoRA r16 (q/k/v/o of full-attention layers + in_proj_qkv/in_proj_z/out_proj of DeltaNet, 14.9M params) active only there;
DeltaNet state restored, so the video stream is unchanged. Beacon K/V of evicted chunks are appended as extra KV and read by the unchanged base model.
Training: 1200 NExT-QA splice samples (same as options B/C), KL to full-KV teacher letters + (1 - cos) final hidden, no labels; ~7.4 s/sample.
Training log: KL with beacons vs window only fell from equal to ~-0.07 lower mid-training.
NExT-QA splice test (600 positions, evidence evicted; results/beacon_nq_summary.csv): full KV 0.700, window only 0.478, untrained beacons 0.468,
trained beacons 0.512 (+0.033 [+0.007,+0.062], ~205 tokens), BUT beacons of another sample 0.505: own minus other 0.000 [-0.019,+0.019], same answer 91%.
Raw later-use same count 0.570; raw 5% 0.643; raw 5% + beacons 0.647 (+0.003).
LVBench (results/beacon_lvb_summary.csv; baseline raw 4096 0.471): + trained beacons 0.478 (+0.006 n.s.), + untrained 0.482, + another video's beacons 0.476,
beacons only 0.384 (window 0.386), raw same count 0.447, budget 4096 beacons + raw 0.433 (-0.039).
Conclusion: the trained beacons learned a content-independent shift (helps in-domain via answer distribution, not via the video), not readable
content. Same failure mode as option C v1 'write = no-write' and as merged tokens: with ~1200 single-question samples, gradients through the
reader do not teach the writer what to store. Step 2 (semantic segments, online updates) not started.

## Beacon overfit check (beacon_overfit.py, 2026-10-21; jobs 33604064 original loss, 33604072 with swap-contrast constraint)
32 training splices with the largest KL(teacher || window only) (1.058 vs pool 0.436), 12 epochs, evaluated on the SAME samples.
Contrast constraint: samples in pairs; loss += relu(0.2 + KL(own memory) - KL(partner's memory)), gradients through both memories.
Epoch 12: original loss KL own 0.066 vs partner 0.165, teacher agreement 0.844 vs 0.875, same answer 84% -> mostly content-independent fitting
(any memory lets the LoRA/beacons push each training question toward its teacher answer). Contrast: KL own 0.068 vs partner 0.559, agreement
0.875 vs 0.688, same answer 69% -> beacons store sample-specific content when the content-free shortcut is blocked.
Attention mass of the answer position on beacon tokens ~0.15-0.23 from the start (the reader does attend to them).
Next: full contrastive training on 1200 samples (beacon_train.py --contrast, results/beacon2), held-out NExT-QA and LVBench (budget-matched).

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

## Trained state / Option C memory + raw details (2026-10-22)
Scripts: tstate_nq.py, tstate_lvb.py, analyze_tstate_nq.py; eval_cr.py, analyze_cr.py. Outputs results/tstate_nq_summary.csv, results/tstate_lvb_summary.csv, results/cr_summary.csv.
- NExT-QA splice (300 q x 2 asks): window only base 0.473 / trained DeltaNet state (b_mem) 0.572; window + raw 5%: base 0.647, trained state 0.640 (-0.007 [-0.058, +0.045]). Clearing the state with raw present costs 0.078-0.088 (base and trained).
- LVBench (1114 q, raw 4096): base 0.469, trained state 0.432 (-0.038 [-0.063, -0.011]); window only 0.385 vs 0.356. Base model state cleared + raw 0.434 (-0.035). The DeltaNet LoRA does not transfer; the base DeltaNet state is useful.
- Option C memory (asks at 120/240/480 s): memory minus window c_mem +0.063, r_cosine +0.051, r_fifo +0.010, r_single +0.012; memory + raw 5% minus raw 5%: +0.004, +0.000, +0.002, +0.002 (all n.s.). Semantic merging beats fifo/single for memory alone (+0.044 / +0.043) but not with raw present (+0.007 / -0.012).
- Conclusion: memory trained without raw details stores what raw details already contain; train with raw present + other-video contrast (memc4.py / train_c4.py).
## memc4 smoke (2026-10-22)
- First version re-read already-compressed tokens (adapter applied twice, slots mixed): at init KL(teacher || memory + raw 512) 0.29-0.65 vs raw-only 0.03-0.07, other-video memory 0.01-0.06. Replaced by an exact per-query online-softmax accumulator (merged unit = compressor applied to all hidden states of the segment).
- Training speed ~7 s/sample on A100 (21-24 GB).

## memc4: bounded segment units + raw details, trained with raw present + other-video contrast (2026-10-22)
Runs (800 interrupted-splice samples each, init r_cosine, K=4, m=16, raw cap 512 during training): c4_sem_exact, c4_time_exact (fixed-time units covering the whole video), c4_single_exact, c4_sem_avg; baselines base_exact / base_avg = r_cosine untrained in the new setting. Eval interrupt_test 300 q x 3 asks; results/c4ev_<run>, results/c4ev_an.txt, results/c4ev_summary.csv.
- memory + raw 512 (balanced by segment) minus raw 512 (balanced by chunk): sem_exact -0.002, time -0.012, single +0.009, sem_avg +0.003 (all CIs include 0). raw 1024: -0.001 / -0.003 / +0.004 / -0.009.
- own minus other-video memory (with raw 512): -0.003 / -0.002 / +0.005 / +0.000 -> memory carries no video-specific content once raw details are present, despite the contrast term (training KL own vs other differed by only ~0.01).
- memory alone minus window: +0.055 / +0.060 / +0.013 / +0.054. Semantic vs fixed-time units: -0.002 [-0.020, +0.016] (memory), +0.003 (with raw). Semantic vs single +0.041. Exact vs average merge: -0.001.
- Earlier semantic > keep-last-4 (+0.041) is explained by coverage of the whole video, not by semantic grouping: fixed-time units with the same coverage match it.
- Balancing raw budget by segment vs by chunk: -0.012 / -0.016 (n.s.).

## Evidence-gap diagnosis and detail-dropout training (2026-10-22)
- evdiag (ev_diag.py, base model, interrupt_test 899 positions): window 0.546, raw 512 0.664, raw 1024 0.693, raw 512 from (last-visit) evidence chunks only 0.652, all last-visit evidence tokens (mean 1953) 0.746, full KV 0.745. Only 12.8% of raw 512 tokens come from last-visit evidence chunks.
- c5_sem / c5_time (train_c4.py --drop_ev 0.5) and evals results/c5ev_*: FLAWED. S['ev_chunks'] covers only the LAST evidence segment; interrupted splices have two evidence visits, so 'without evidence details' kept the first visit (removal cost only 0.006-0.014). memory + raw without evidence details minus raw without: base -0.004, c5_sem +0.007, c5_time +0.010 (n.s.) - not interpretable.
- Fix: memc4.all_ev_chunks(s) (all evidence segments; matches last-segment labels 300/300; mean 5.4 vs 2.7 chunks). Rerun c6_sem / c6_time training (drop all evidence chunks' raw tokens with p 0.5) and results/c6ev_{base_exact,c6_sem,c6_time}; analysis PRE=c6ev python analyze_c5.py base_exact c6_sem c6_time.

## Detail dropout with ALL evidence visits (c6, 2026-10-22)
Training c6_sem / c6_time (train_c4.py --drop_ev 0.5, all_ev_chunks), 800 interrupted splices, init r_cosine; eval results/c6ev_{base_exact,c6_sem,c6_time} (interrupt_test 300 q x 3 asks); results/c6ev_an.txt, c6ev_summary.csv.
- Removing all evidence chunks' raw tokens from raw 512 costs 0.090 / 0.099 / 0.112 (base / sem / time); raw 512 keeps on average 131 evidence tokens.
- memory + raw 512 without evidence details minus raw 512 without: base +0.018 [-0.013, +0.049]; c6_sem +0.034 [+0.004, +0.067]; c6_time +0.049 [+0.019, +0.082]. raw 1024: +0.032 / +0.036 / +0.045.
- own minus other-video memory (raw without evidence): +0.005 / +0.015 [-0.005, +0.033] / +0.023 [+0.003, +0.042].
- with details present memory adds nothing (-0.004 / +0.001 / -0.011). Memory alone minus window +0.047 / +0.049 / +0.053.
- trained minus untrained (memory + raw without evidence): sem +0.009, time +0.021 (n.s.); semantic minus fixed-time -0.011 [-0.030, +0.007].
- Conclusion: the general memory carries video-specific evidence content that is used when details are lost (recovers ~35-45% of the loss); detail-dropout training strengthens it modestly; semantic units are not better than fixed-time units here. Other-video accuracy 0.5758 identical in all three runs is coincidental (0/884 identical logits).

## Routing accuracy vs true source video (route_diag.py, analyze_route.py, results/route_*, 2026-10-22)
Interrupted splices, 300 q x 3 asks; at ask time ~24.5 evicted chunks from ~9.6 source videos (evidence ~5 chunks).
- max 4 items: evidence visits in the same item semantic untrained 0.938 / trained (c6_sem) 0.950 / fixed-time (c6_time) 0.584; ARI vs source video 0.317 / 0.331 / 0.261; share of the evidence item's chunks that come from the evidence video 0.246 / 0.251 / 0.280.
- max 2 items: same item 0.986 / 0.992 / 1.000; ARI 0.078 / 0.072 / 0.028; purity 0.183 / 0.183 / 0.178.
- Semantic routing joins the two visits mostly because it builds one large mixed item (~20 chunks, ~75% from other videos): cosine threshold 0.6 too lenient + pair-merging when full. Training barely changed routing. Explains why semantic units' general memory was not better than fixed-time units (diluted evidence summary).
- Next: more, smaller items at the same total tokens (e.g. 16 x 4), routing supervised by same-source-video labels from the constructed streams, and eviction instead of forced pair merges.

## Video model as offline segmentation teacher, Breakfast (bf_vlmseg.py, bf_vlmseg_an.py, 2026-10-22)
54 test videos (P09-P15 cam01, 28-160 s). Model watches the whole video (1 fps) and writes 'start-end: action' lines; same name for recurring actions.
Qwen3.5-9B / Qwen3-VL-8B: 1 s ARI by action name 0.190 / 0.177 (by segment index 0.276 / 0.280; uniform split with the same count 0.287 / 0.227);
boundary F1 +-2 s 0.312 / 0.374 (uniform 0.331 / 0.358), +-5 s 0.433 / 0.421 (uniform 0.475 / 0.447); 16 s chunk ARI 0.244 / 0.226 (earlier online summary-token cosine 0.320);
segments 12.9 / 17.8 vs ground truth 6.9; repeated names 10.4 / 14.0 vs 1.7 (hallucinated alternating cycles on a fixed time grid).
Conclusion: whole-video timestamped segmentation by these models is no better than a uniform split; not usable as a teacher. Qwen3.5-35B-A3B is no longer on disk.
Next: per-clip action question + grouping by answer text (bf_vlmclip.py).

## Video model per-clip action labels, Breakfast (bf_vlmclip.py, results/bfc*_*.json, 2026-10-22)
Ask 'what is the person doing' per 8 s / 16 s clip (1 fps), group clips by answer text. First prompt contained examples ('crack egg', 'pour milk', 'take cup') that became the top answers (prompt bias); rerun without examples (bfc2_*).
Without examples, within-video P(same answer | same action) vs P(same answer | different action): 9B 8 s 0.241 / 0.239, 9B 16 s 0.339 / 0.313, Qwen3-VL-8B 8 s 0.258 / 0.217, 16 s 0.313 / 0.268.
ARI by exact answer 0.071 / 0.263 / 0.092 / 0.200 (per-video ARI averaging inflates trivial baselines when all clips of a video have different actions: 'every clip separate' 0.074 at 8 s, 0.294 at 16 s).
Answers are generic ('stirring food' for crack/fry/pour oil) or wrong ('cutting vegetables' in a coffee video). Conclusion: 8-9B video models at 1 fps / 320x240 do not give action-level semantic labels on Breakfast; not usable as a segmentation teacher. The model's own summary-token hidden states (pair AUC ~0.69) carry more action information than its text answers.

## Upper bound: route by true merge cost (oracle_route.py, analyze_orc.py, results/orc_*, 2026-10-22)
Same compressor (c6_sem), K=4 x 16 tokens, interrupted test 300 q x 3 asks. Cost of a unit = attention-mass-weighted relative error of attention outputs of the newest chunk's queries (64 per layer) vs raw KV of its member chunks; open new while < K units, else take the cheapest merge (no threshold). Oracle keeps raw KV of all evicted chunks.
- memory gain when all evidence details are removed (memory + raw 512 without evidence minus raw 512 without evidence): cosine threshold +0.034, fixed-time +0.043, merge cost all layers +0.031, deep layers +0.036; all routing differences vs fixed-time within +-0.008 (n.s.).
- routing: all layers ARI 0.293, evidence visits in same unit 0.228, evidence unit purity 0.269, balanced sizes; deep layers collapse into one unit (largest 20.8 chunks, ARI 0.029).
- Conclusion: in this test bed the way units are formed (cosine / fixed time / current-query merge cost) does not change QA; the general memory's gain when details are lost (~+0.03-0.04) is independent of grouping. The current-query cost measures relevance to what is being watched now (evidence gets little mass, so it is cheap to merge anywhere), not event identity.
- Related work found: StreamForest (2509.24871, bounded event memory, merges adjacent event nodes by similarity / merge count / time penalties), VideoScaffold (2512.22226, next-frame prediction error segmentation), VideoLLaMB SceneTiling (2409.01071), HEM-LLM (2409.06299), Future Forcing (2605.30083, merges KV tokens by future-query attention profiles, video generation), KeepKV (2504.09936, attention sag), rate-distortion survey of memory compaction (2607.08032).

## Which details to drop: per chunk vs per segment, equal vs by need (detail_alloc.py, analyze_dal.py, results/dal_*, 2026-10-22)
Interrupted test 300 q x 3 asks; K=4 general units (c6_sem with semantic routing, c6_time with fixed-time routing) + raw cap 256 / 512, no manual removal.
need of a chunk = relative error of attention outputs (32 own-token probes, 8 full layers) when its candidate details are replaced by its unit.
- memory + raw, differences vs per-chunk equal quota: all within -0.015..+0.004 (n.s.) for both routings and both caps. Per-segment by-need keeps more evidence tokens (512: 150 / 156 vs 132) but QA is unchanged.
- need is saturated: evidence chunks 0.93 / 0.97 vs other chunks 0.90 / 0.93 -> a 16-token unit for ~6 chunks reconstructs almost none of the token-level details, so need carries little information.
- memory on top of per-chunk raw: +0.004 / +0.009 (semantic, 256 / 512), +0.018 / +0.004 (fixed-time), n.s.
- Conclusion: segment-aware detail allocation gives no QA gain in this test bed; the general units are too coarse (relative error ~0.9) to stand in for any chunk's details.

## Larger general units at a fixed total budget of 576 tokens (train_c4.py --m 64/128, eval_m.py, analyze_evm.py, results/evm_*, 2026-10-23)
m64 / m128: queries tiled from c6_time (noise 0.02), learned key gain for memory tokens, fixed-time routing, raw cap 320 / 64 in training, detail dropout 0.5, 800 samples.
- unit error on the details of the chunk written into it: m16 0.937, m64 1.033, m128 1.031 -> more tokens per unit did NOT make units more specific.
- memory alone: 0.604 / 0.589 / 0.576 (window 0.54). memory + raw minus raw 576 (same total): -0.014 / -0.023 / -0.082 [-0.122, -0.045].
- all evidence details removed: memory + raw minus raw 576 without evidence: +0.042 / +0.042 / +0.025; own minus other video +0.019 / +0.017 / +0.023.
- Conclusion: capacity is not the bottleneck; with single-question distillation the compressor stays coarse. Trading raw details for general tokens costs accuracy when details are available. m64 numbers on 280 of 300 questions.

## Reconstruction objective on the Option C compressor (train_c7.py, results/evm_rec16 / evm_rec64, 2026-10-23)
QA distillation + per-unit loss: relative attention-output error (own-token + future probes vs raw KV of member chunks) + 0.02 x squared log-mass error; init c6_time, fixed-time routing, detail dropout 0.5, 800 samples. Training: unit error 0.97 -> 0.54 / 0.53, log-mass error 74 -> 11-13, key gain 1.10-1.17.
- eval unit error: rec16 0.593 (QA-only 0.937), rec64 0.586 (QA-only 1.033).
- QA unchanged: rec16 minus m16 (memory + raw 512) +0.008 [-0.011, +0.028]; rec64 minus m64 +0.002; memory alone +0.004 / +0.017.
- fixed total 576: memory + raw minus raw 576: rec16 -0.013, rec64 -0.031 [-0.063, -0.000]; with all evidence details removed: +0.042 / +0.052; own minus other video +0.017 / +0.032 [+0.013, +0.050].
- Conclusion: units became much more specific in attention-output space, but this does not change answers; per token, raw details remain worth more whenever they exist. rec64 on 280 of 300 questions.

## LVBench: general memory at a fixed total budget of 4096 tokens (lvb_mem.py, analyze_lvm.py, results/lvm, 2026-10-23)
76 videos / 1114 MCQ, base model stream (memory used only at answer time, not shown to later chunks), raw details per-chunk equal quota of top-10% later-use candidates. Writers trained on NExT-QA interrupted splices (fixed-time routing).
- window 0.385; raw 4096 0.477 (raw 4032 0.476, 3840 0.472, 3072 0.466).
- memory + raw minus raw 4096 (video bootstrap): QA-only 16x4 -0.022 [-0.034, -0.008]; reconstruction 16x4 -0.023 [-0.041, -0.004]; 16x16 -0.029; 64x4 -0.025 [-0.040, -0.011]; 64x16 -0.034 [-0.052, -0.017].
- memory + raw minus raw at the same raw cap: -0.021 to -0.024 (all significant) -> the general memory actively distracts, not only costs budget.
- memory alone minus window: -0.009 to -0.021 (n.s. to marginal).
- summarization (n=28): raw 0.393 vs memory configs 0.393-0.464 (too few to conclude).
- Conclusion: memories trained on NExT-QA splices do not transfer to hour-long LVBench and hurt by about 0.02. Caveats: train/test mismatch (memory visible during the stream in training, not here); domain shift.

## Code audit and general/detail fusion tests (2026-10-23)

**Audit (diag_audit.py → results/diag_audit.json)**
- The key path (k_proj → k_norm → RoPE) recomputed from captured hidden states equals the model's cached keys: relative error 0 at all 8 full-attention layers. Our query function matches the model source (q_proj split into query and gate → q_norm → RoPE): error 0. Exact merge (two halves compressed and merged vs whole chunk): relative error 1.9e-7.
- BUG: in the 64-token checkpoints (QA-only and reconstruction), each learned query still has cosine 0.9998 with its tiled copies after training. A 64-token unit is effectively 16 tokens repeated 4 times. The "larger units do not help / capacity is not the bottleneck" result is therefore invalid.
- Overlap: the writer compresses the whole evicted chunk while the raw store keeps a subset of the same tokens.
- Answer-time attention share (last question token, averaged over heads):
  - Splices (64 memory + 512 raw): memory 2–21% per layer, mean ≈8.5%.
  - LVBench (64 memory + 4032 raw): memory 1–16%, mean ≈6%. Per token, a memory token gets ≈9× the attention of a raw token.
- Fixed-time units on LVBench (≈115 chunks): the first two units each cover about half the video; the last two hold only the most recent chunks.
- Train/eval differences noted: the training raw store is labelled by segment, the eval store by chunk. In training the memory is shown to later chunks; in the LVBench evals it is not.
- Run-to-run nondeterminism: the same condition (raw 4096, LVBench) in separate runs flips 4–6% of predictions, and accuracy differs by up to 0.013. Only within-run paired comparisons are reliable; cross-run differences under ≈0.015 are noise.

**Complementary vs overlapping fusion (lvb_comp.py / ev_comp.py, base-model stream, writers QA-only c6_time and reconstruction rec16)**
- Complementary means the general memory compresses only tokens that are not raw candidates; tokens the raw store later drops are folded back into their unit by exact merge.
- Without evidence details, for complementary fusion the evidence raw tokens are folded into their units.
- LVBench, total 4096:

  | Comparison | QA-only | Reconstruction |
  |---|---|---|
  | complementary minus overlapping | −0.004 [−0.012, +0.003] | +0.000 [−0.006, +0.006] |
  | memory + raw 4032 minus raw 4032 | −0.010 to −0.014 | −0.010 to −0.014 |

  About 13.8k tokens per video are folded back.
- Splices, total 576:
  - complementary minus overlapping: −0.001 / −0.002.
  - memory + raw 512 minus raw 576: −0.003 to +0.001.
  - Without evidence details, memory + raw 512 minus raw 576: +0.041 / +0.041 (complementary) and +0.041 / +0.044 (overlapping). All CIs exclude 0.
- Conclusion: the token overlap is a negligible fraction (raw keeps ≈4k of ≈100k tokens), so it is not the cause.

**Answer-time key gain and positions (lvb_gain.py, LVBench)**

Memory + raw 4032 minus raw 4032:

| Key gain | QA-only | Reconstruction |
|---|---|---|
| 0.5 | +0.003 [−0.004, +0.009] | +0.004 [−0.003, +0.011] |
| 0.75 | −0.003 | −0.003 |
| 1.0 | −0.017 | −0.017 |
| 1.25 | −0.034 | −0.039 |

- Unit token positions at the segment end, the segment middle, or spread over the segment: no difference (−0.022 to −0.013 at gain 1).
- The memory is too loud for the untrained reader. Turning it down only makes it neutral, never positive, when details are present.

## Joint reconstruction: unit + surviving details (train_c8.py → runs/jrec16, 2026-10-23)

- **Objective.** Each unit, together with the raw details that survive for its chunks, must reproduce the attention output and mass of the full chunks (own-token and future probes). Everything else is as in rec16 (init c6_time, 800 samples, raw cap 512, evidence-detail dropout 0.5).
- **Training log.** The logged error (unit + details) went 0.75 → about 1.05 → 0.59. rec16's logged 0.593 is the unit-alone error, so the equal values are a coincidence between different quantities.

**Reconstruction check (rec_check.py → results/rec_check.json; 20 train and 20 test samples, same store as in training, evidence details kept)**

The raw store returns on average 128 detail tokens per unit, so details do enter the loss. Unit error is the relative attention-output error.

| Setting | rec16 | jrec16 |
|---|---|---|
| Train: unit alone | 0.562 | 0.767 |
| Train: unit + details | 0.513 | 0.484 |
| Train: details alone | 0.869 | 0.871 |
| Test: unit alone | 0.574 | 0.783 |
| Test: unit + details | 0.698 | 0.651 |
| Test: details alone | 1.24 | 1.26 |

- The joint objective works as intended in reconstruction space: the unit leans on the details.
- On test streams (twice the tokens per unit), adding details to an rec16 unit makes the error worse than the unit alone. The overlap is visible in attention space even though it did not show up in QA.
- The learned queries of the two checkpoints have cosine 0.998. Key gain: rec16 1.18, jrec16 1.12.

**QA (ev_j.py, lvb_j.py; one run with all three writers)**
- Splices, memory + raw 512 minus raw 576:
  - all details present: +0.001 / +0.006 / +0.003 (QA-only, reconstruction, joint);
  - without evidence details: +0.044 / +0.037 / +0.038.
- Joint minus reconstruction: −0.002 [−0.020, +0.014] with all details, +0.001 without evidence details.
- LVBench, memory + raw 4032 minus raw 4032 (QA-only / reconstruction / joint):
  - key gain 1.0: −0.015 / −0.019 / −0.015;
  - key gain 0.5: −0.003 / −0.003 / +0.002.

**Conclusion.** The joint objective changes reconstruction behaviour (unit + details error −0.03 to −0.05) but not QA. All three writers give the same QA pattern: about +0.04 when evidence details are missing, about 0 when they are present, and harm on LVBench at gain 1. The training objective of the writer is not what limits QA. Reconstruction under chunk and future probes again does not transfer to answers.

**Follow-up.** 64-token units retrained with tile noise 1.0 × the query standard deviation (runs/rec64n, job 33728564). The earlier 64-token checkpoints were 16 duplicated tokens.

## 64-token retrain, tight budgets, trained reader (2026-10-24)

**64-token units retrained with diverse queries (rec64n, tile noise 1.0; ev_m64.py)**
- Cosine between a query and its copies: 0.70 (old checkpoint: 0.9998).
- Memory alone minus window only: +0.059 (16 tokens), +0.065 (old 64), +0.070 (new 64). The new 64 is +0.011 over 16 tokens (n.s.).
- Memory + raw 320 minus raw 576: −0.012 (n.s.). Without evidence details: +0.044.
- Raw details saturate: raw 512 = raw 576 = 0.662, raw 320 = 0.628.

**Total budgets where details are not saturated (ev_budget.py, results/evbud)**
- Raw only: 64 → 0.574, 128 → 0.593, 192 → 0.610, 256 → 0.616, 320 → 0.635, 512 → 0.655, 576 → 0.665. Window only 0.544.
- Memory (16 × 4) + raw (total − 64) minus raw total (QA-only / reconstruction writer):

  | Total | QA-only | Reconstruction |
  |---|---|---|
  | 128 | +0.019 | +0.020 |
  | 192 | +0.009 | +0.016 |
  | 320 | +0.003 | +0.009 |
  | 576 | −0.003 | +0.004 |

  All single points are n.s. (CI ±0.03), but the trend is monotone in both writers.
- Without evidence details: +0.037 to +0.053 at every budget (all significant).
- Memory alone (64 tokens) minus raw 64: +0.031 [−0.003, +0.068] (QA-only), +0.022 (reconstruction). 64 memory tokens are worth about 128–192 raw tokens.

**Trained reader (reader_c.py, runs/reader_c, results/reader_c)**
- Setup:
  - Two LoRA readers (r=16, q/k/v/o of the 8 full-attention layers, active only while the question is read), trained on 1259 interrupt_train samples.
  - Reader A is trained on raw 576. Reader B is trained on memory (QA-only writer, 4 × 16) + raw 512.
  - Evidence-detail dropout 0.5; loss = KL to the full-KV teacher + 0.5 CE.
- Main comparison: reader B on memory + raw 512 = 0.686 vs reader A on raw 576 = 0.689, difference −0.002 [−0.024, +0.020].
- With all details, reader B on own memory minus another video's memory: −0.005 [−0.021, +0.012]. With details present, even the trained reader does not use memory content.
  - Reader B on raw 512 without memory gives 0.670; another video's memory restores 0.689. That gap is a format effect, not content.
- Without evidence details:
  - reader B (memory + raw 512) minus reader A (raw 576): +0.029 [+0.002, +0.056];
  - own minus other video memory: +0.024 [+0.002, +0.044];
  - for the base model the same comparison is +0.038. Training the reader did not enlarge the memory benefit.
- Reader gains over the base model:
  - reader A on raw 576: +0.022;
  - reader A on window only: +0.042 (answer prior / style);
  - reader B on memory + raw 512: +0.026.

**Conclusion**
- A trained reader does not unlock additive value of the general memory when details are present. The memory's information is redundant with the retained details for these questions; it is not merely unreadable.
- The memory's value is compensation: it grows as details become scarce or lost, and is roughly zero when details are adequate.
- Untested parts of the idea:
  - a real semantic segmentation (cosine units had purity 0.25; fixed-time units were used);
  - questions that need cross-segment aggregation.

## Semantic merging of fixed 16 s chunks (2026-10-24, overnight)

Input is fixed 16 s chunks; semantics enter only through which unit an evicted chunk is merged into. Compressor = QA-only writer (c6_time) for all
rules, so only grouping differs. Decisions are made on QA accuracy.

**Step 1: offline rule search (feat_seg.py → results/segfeat; seg_sim.py → results/segsim*_K*.csv)**
- Per-chunk features: mean visual state at the 8 full-attention layer inputs. Metrics: both evidence visits in one unit, evidence coverage and purity of the evidence unit.
- Train streams, 4 units:
  - fixed time: visits in one unit 0.24, coverage 0.60, purity 0.62;
  - centered cosine threshold (layer 23, threshold 0.8–0.9): 0.96, 0.82–0.84, 0.75.
- Uncentered features collapse into one unit, the earlier failure mode. Centering by the running stream mean is the key.

**Step 2: QA of similarity merging across time (ev_route.py, rules1 → results/evrt)**
- Grouping metrics improve a lot, but QA is −0.010 to −0.013 vs fixed time (memory + raw 512); the collapsed variant is −0.022 without evidence details.
- Breakfast (bf_route.py → results/bf_route2_K4.csv): centered rules reach dish ARI 0.57–0.64 vs 0.13 for fixed time, but action ARI 0.03–0.07 vs 0.26. Similarity merging across time breaks temporally contiguous events.

**Step 3: oracle groupings (results/evrt2, evrt3; 300 test streams)**

Each value is minus fixed time.

| Oracle grouping | Units | Memory alone | Memory + raw | Without evidence details |
|---|---|---|---|---|
| Each evidence visit in its own pure unit | 4 | +0.019 [+0.001, +0.037] | +0.009 | +0.022 [+0.007, +0.038] |
| All evidence in one pure unit | 4 | +0.004 | −0.001 | +0.012 |
| True content boundaries | 4 | 0.000 | | |
| True content boundaries | 8 | | | +0.012 |

- Lesson: units should be contiguous and pure; revisits with complementary content should not be merged; capacity (number of units) matters.

**Step 4: boundary detection (bnd_auc.py, bnd_q.py)**
- 1 − cosine of consecutive chunks' mean visual state (raw) detects true content switches with AUC 0.96–0.985 at every layer.
- At layer 23 with threshold 0.08: recall 0.93, false alarms 0.07.

**Step 5: large evaluation (rules4; 900 held-out interrupt_train streams not used by any writer + 300 test streams = 1199 streams, 2132 asks; results/evrt4)**

Each value is minus fixed time with the same number of units.

| Rule | Units | Memory alone | Memory + raw (576 − 16K) | Without evidence details |
|---|---|---|---|---|
| Detected boundaries + merge most similar adjacent pair (centered) | 16 | +0.016 [+0.006, +0.026] | +0.010 [+0.000, +0.019] | +0.023 [+0.012, +0.033] |
| Same | 8 | +0.011 [+0.002, +0.020] | +0.004 | +0.015 [+0.006, +0.025] |
| Oracle content boundaries | 16 | +0.014 | +0.012 | +0.025 |
| Oracle content boundaries | 8 | +0.005 | +0.005 | +0.016 |
| Adjacent-only similarity merging (no boundary detection) | 8 / 16 | +0.011 / +0.012 | 0.000 | +0.013 / +0.011 |
| Same | 4 | ≈0 | ≈0 | ≈0 |

- Versus raw 576 at the same total:
  - without evidence details: +0.077 (8 units) / +0.087 (16 units) for detected boundaries, vs +0.063 / +0.065 for fixed time;
  - with details: −0.008 (8 units) / −0.017 (16 units).
- LVBench (lvb_route.py, results/lvrt; QA-only writer, 4 or 16 units): all rules within ±0.006 of fixed time. Memory alone is below window-only there, so grouping cannot matter.

**Conclusion so far**

The semantic merge that works on fixed chunks is boundary-based:
1. start a new unit when the consecutive-chunk visual change exceeds a threshold;
2. at capacity merge the most similar adjacent pair (features centered by the running stream mean);
3. never merge across time.

It matches oracle content boundaries and needs enough units (8–16) to show.

**In progress:** fine-tunes from c6_time with the matching grouping at 8 units (train_c4.py; runs/c8_bound8 with route 'bound' added to memc4.Writer4, vs runs/c8_time8). They will be evaluated as a 2×2 grid of training grouping × eval grouping.

**Step 6: training grouping × evaluation grouping (8 units, memory 128 + raw 448 = 576; results/evrt5; 1199 streams, 2132 asks)**

Writers fine-tuned from c6_time on 400 interrupt_train samples (train_c4.py, evidence-detail dropout 0.5): runs/c8_time8 (fixed time) and runs/c8_bound8 (route 'bound': detected boundaries at threshold 0.08, merge most similar adjacent pair).

| Writer \ eval grouping | Fixed time: memory alone | Fixed time: memory + raw 448 | Fixed time: without evidence details | Detected boundaries: memory alone | Detected boundaries: memory + raw 448 | Detected boundaries: without evidence details |
|---|---|---|---|---|---|---|
| Original c6_time | 0.584 | 0.645 | 0.577 | 0.596 | 0.645 | 0.593 |
| Fine-tuned, fixed time | 0.599 | 0.659 | 0.597 | 0.618 | 0.659 | 0.611 |
| Fine-tuned, boundary | 0.599 | 0.665 | 0.589 | 0.622 | 0.673 | 0.613 |

Baselines: raw 576 = 0.661, raw 448 = 0.639, window only = 0.523.

- Matched boundary minus matched fixed time:
  - memory alone +0.023 [+0.012, +0.035];
  - memory + raw +0.013 [+0.003, +0.023];
  - without evidence details +0.016 [+0.005, +0.028].
- Boundary-trained, boundary-eval memory + raw 448 minus raw 576: +0.012 [−0.002, +0.026]. This is the first positive point estimate for general memory + details over details alone at the same total. The fixed-time matched version gives −0.001.
- Without evidence details, minus raw 576: +0.097 (boundary matched) vs +0.081 (fixed-time matched).

**Next:**
- longer training (800 samples; runs/c8_bound8L vs c8_time8L);
- matched comparison at 16 units (memory 256 + raw 320; runs/c8_bound16 vs c8_time16).

**Step 7: longer training and 16 units (results/evrt6; same 1199 streams)**

| Writer (matched train/eval grouping) | Memory alone | Memory + raw (576 − 16K) | Without evidence details |
|---|---|---|---|
| 8 units, 800 samples, fixed time | 0.587 | 0.648 | 0.582 |
| 8 units, 800 samples, boundary merging | 0.619 | 0.666 | 0.621 |
| 16 units, 400 samples, fixed time | 0.600 | 0.645 | 0.600 |
| 16 units, 400 samples, boundary merging | 0.624 | 0.664 | 0.624 |

Baselines: raw 576 = 0.662; raw 576 without evidence details = 0.517.

- Boundary minus fixed time:
  - 8 units / 800 samples: memory alone +0.032 [+0.021, +0.043], memory + raw +0.017 [+0.007, +0.028], without evidence details +0.040 [+0.028, +0.052];
  - 16 units / 400 samples: +0.024 / +0.019 / +0.023 (all significant).
- Versus raw 576 at the same total:
  - with details: boundary +0.004 (8 units) / +0.002 (16 units), i.e. break-even; fixed time −0.014 / −0.016;
  - without evidence details: boundary +0.105 / +0.107 vs fixed time +0.065 / +0.083.
- The 8-unit / 400-sample result of +0.012 vs raw 576 (step 6) did not grow with longer training (+0.004 here). Treat memory + details vs details at equal total as break-even, not a gain.

**Breakfast check of boundary detection on natural action boundaries (bf_route.py, results/bf_route3_K*.csv)**
- Visual-change boundaries do not find action boundaries within one kitchen: action ARI 0.11–0.13 vs fixed time 0.21–0.26.
- The working rule detects content or scene switches (as in the interrupted splices), not fine-grained actions.

**Step 8: LVBench with the boundary-trained writer (lvb_route.py → results/lvrt2; 8 units, memory 128 + raw 3968)**
- Boundary minus fixed time:
  - fine-tuned writers: memory alone +0.004, memory (key gain 0.5) + raw −0.004;
  - original writer: −0.004 / −0.004.
- Memory alone is still below window-only (−0.008 to −0.014).
- No transfer to LVBench. The writers are trained on NExT-QA splices whose boundaries are content switches; on hour-long natural videos the memory itself carries little usable content.

**Overall (semantic merging)**
- The working semantic merge of fixed chunks is boundary-based and contiguous.
- It gives significant QA gains over fixed-time merging on interrupted splices: +0.017 to +0.040, larger when trained with the same grouping and with 8–16 units.
- It turns memory + details from a net cost (−0.015) into break-even against details alone at the same total.
- Not yet shown: natural event boundaries (Breakfast actions) and natural long video (LVBench).

## What counts as "the same unit": Breakfast check and task-defined merge cost (2026-10-24)
**Breakfast (bf_bq.py, results/bf_bq_K{4,8}.csv; 40 test videos, 368 chunk pairs, action-change base rate 0.35; thresholds = quantiles of train-person change).**
Action-change AUC: mean visual states 0.55-0.61, summary-token states 0.57-0.66. Action ARI: fixed time 0.257 (4 units) / 0.208 (8 units); best summary
config ~0.27 / 0.26 (best of 24 configs, selection bias); visual means 0.10-0.18. Dish ARI: all boundary features 0.26-0.41 vs fixed time 0.13-0.17.
Conclusion: action labels are a sanity check only; fixed time ties on action ARI, so the metric rewards even cuts.

**Merge cost (merge_cost.py, results/mcost/; 60 clean test streams, 2256 adjacent chunk pairs, 891 across a segment boundary).** Later queries = 64
random tokens per layer from chunks k+6..k+13 (pair already evicted); reference = their attention over the pair's exact tokens; writer runs/c8_bound8L.
- Writer memory reproduces the pair poorly: relative error 1.197 (two units) vs 1.203 (merged); 1-cos error 0.404 vs 0.411. Merging adds only ~2% on
  top of the per-unit loss -> per-unit fidelity, not grouping, dominates.
- Scale-free writer merge cost: boundary AUC 0.904; Spearman with layer-23 change 0.853 (within segment 0.729) - largely the same signal as the change feature.
- Writer-free readout distance (1-cos between what later queries read from chunk k alone vs chunk k+1 alone): boundary AUC 0.744; median within 0.164 vs
  across 0.248; 24.3% of within-segment pairs read more differently than the median boundary pair; 10.1% of boundary pairs read more alike than the median
  within pair. Spearman with layer-23 change 0.513 (within segment 0.317). Strongest at early layers (AUC 0.894 at layer 3, 0.869 at 7, ~0.58 at 27/31).

## In-distribution detail store: real tokens with counts (ev_rep.py, results/evrep, 2026-10-24)
300 clean test streams, 899 asks; every evicted token kept (mean 17,564), base model, window 4096. Representative = a REAL evicted token repeated
count times (== +log(count) on its attention score; checked equal to duplication, max diff 4e-16). Groups: greedy, most-used token first, members =
tokens of the same scope with cosine of layer-23 input states > threshold. Scope = online segment (layer-23 chunk-mean change > 0.08) unless stated.
- full 0.751, window only 0.542.
- All evicted as representatives (no budget): similarity 0.95/0.9/0.85/0.8 -> 0.750/0.758/0.756/0.749 (stored 99/94/83/69%), KL to full <= 0.009;
  0.7 0.732 (41%), 0.6 0.727 (22%), 0.5 0.710 (11%, -0.041 [-0.078,-0.009]). Graceful; no collapse. Counted once vs counted, and most-recent vs
  most-used member as representative: no difference at this level.
- Fixed number of stored tokens B (paired vs exact most-used): groups at similarity 0.7 counted: 128 +0.034 [+0.002,+0.069], 256 +0.039 [+0.006,+0.076],
  512 +0.033 [+0.000,+0.068], 1024 +0.016 n.s.; KL lower at every B (significant). Counted once: +0.011/+0.019/+0.022*/+0.016 -> part of the gain is
  diversity, counts add ~+0.01. Equal share per segment (content-blind): 128 -0.072 (sig), neutral at 256-1024.
  Levels: 512 exact 0.651, groups 0.7 0.684, full 0.751.
- Grouping scope at 512 / 0.8: within chunk +0.001 vs within segment; whole stream -0.011 n.s. -> segmentation does not matter for this store.
- Single-layer question readout error vs answer KL across conditions: Spearman 0.66 per ask (0.60 pooled) within this in-distribution family.
**Online read-distance proxy (merge_cost2.py, results/mcost2):** queries of the next 3 chunks (pair still inside the window) vs future read distance:
Spearman 0.769 (within segment 0.801), boundary AUC 0.762; next chunk only 0.624/0.608; layer-23 change 0.515/0.331.
**Code check of train/eval mismatches:** confirmed - train_c4.py uses stream4 (memory prepended for every later chunk; raw store 'seg' labels),
ev_route/lvb_route never show memory to later chunks and use per-chunk raw labels with top-10% candidates.

## LVBench failure analysis: where does full KV fail? (lvb_evonly.py, results/lvb_evonly, 2026-10-24)
Hypotheses stated before the run: H1 distraction (evidence-only beats full KV by >0.02 and fixes >=25% of its errors), H2 integration (long spans /
counting / summarization not helped by evidence-only), H3 perception (2 fps 448x336 beats 1 fps 320x240 on short spans). 1114 MCQ, 76 videos;
full KV / window / store from results/lvb_store (streamed 1 fps 320x240, questions at video end); evidence = [a-5, b+5] s, absolute timestamps.
- question only 0.277, window 0.386, store 5% 0.494, full KV 0.597, evidence-only 1 fps 0.650, evidence-only 2 fps 448 (spans <=120 s) 0.730.
- H1 supported (marginally): evidence-only minus full +0.053 [+0.020, +0.087] (video bootstrap); fixes 38.1% of the 449 full-KV errors, breaks 16.8%
  of the 665 correct ones (net +59 questions). Largest for key information retrieval +0.090 and entity recognition +0.083; spans <=30 s +0.068.
- H2 supported in direction: spans >10 min -0.032 n.s.; reasoning -0.053, summarization -0.049, temporal grounding -0.013 (all n.s.).
  Counting (125 q): full 0.368, evidence-only 0.416. Long-span errors are only 11% of full-KV errors.
- H3 supported: 2 fps 448 minus 1 fps 320 evidence-only (spans <=120 s) +0.060 [+0.034, +0.085] (3.3x tokens).
- Full-KV error classes: short span, wrong even with evidence at both resolutions 40%; fixed by evidence-only (locating/distraction) 38%;
  span >10 min 11%; fixed only by higher resolution 11%. 20% of the errors are answerable from the question alone.

## Audit of the LVBench question-aware upper bound in lvb_seg.py (2026-10-24, code reading only)
- The question hidden states used for scoring come from answer() on a copy of the WINDOW cache (cq = deepcopy(cache)), not from the full cache cA:
  the question tokens never saw the evicted video, so the scores are retrieval by a question without context, not the attention the full-KV model uses.
- Scores sum attention of ALL question tokens (instruction, question, all options, template) over all heads and all 8 full-attention layers, and one shared
  token set is kept for every layer.
- Scores use cA keys, but the KV put back comes from the windowed stream (different context when computed); minor.
=> 'question-aware 4096 upper bound 0.573 < full KV 0.601' does not establish that question attention cannot locate evidence; it is a weak bound.
Related prior evidence on the recurrent state: clearing the base DeltaNet state with a raw store present costs -0.035 on LVBench and -0.08 on NExT-QA
(section 'Trained state / Option C memory + raw details'), so the whole-video state is useful there; 'whole-video state + ALL evidence KV' was never run.

## Long training streams (make_long.py -> data/long_train.json, 2026-10-24, CPU only)
1500 streams from NExT-QA train-split videos only (333 evidence videos, filler pool 687, no repeats inside a stream, no black frames):
pre-filler 1-5 min | evidence first half | 30-120 s interruption | evidence second half | post-filler 10-50 min | question at the end.
Total 36.9 min mean [13.8, 58.2]; question distance 30.8 min mean [10.1, 51.1]; 55 fillers per stream. ~98k visual tokens per stream at 1 fps / 16 s chunks.
Purpose: test whether the short (~6 min) training horizon is why trained memories carry no usable content and do not transfer to LVBench.

## Re-feeding evidence: recurrent state vs positions (lvb_reenc.py, results/lvb_reenc, 2026-10-24; OFFLINE mechanism check, uses annotated evidence)
LVBench, 974 questions (evidence span <= 600 s and fully evicted), 76 videos, same streamed chunks re-fed. Accuracy: window 0.370;
(1) whole-video state + window + evidence KV 0.619; (2) whole-video state + window + evidence re-fed after the current position 0.624;
(3) fresh state, evidence re-fed at original positions 0.672; (4) fresh state, re-fed at small positions 0.669.
Paired (video bootstrap): 2-1 +0.005 [-0.017,+0.028]; 3-1 +0.053 [+0.030,+0.077]; 4-3 -0.003 [-0.013,+0.007]; 3-2 +0.048 [+0.022,+0.074].
By span: 0-30 s 3-1 +0.056; 30-120 s +0.071; 120-600 s +0.000 (n=105).
Conclusion: the evidence-only advantage comes from the DeltaNet recurrent state having seen the whole hour; positions do not matter (RoPE is relative);
re-watching with the old state does not help. The early partial result (76 q, -0.019) was noise.

## Re-feeding factorial: answer-time state x window x evidence encoding (lvb_fact.py, results/lvb_fact, 2026-10-24; OFFLINE mechanism check, uses annotated evidence)
Same stream and the same 974 questions as lvb_reenc (evidence <= 600 s, fully evicted). "Clean evidence KV" = evidence chunks re-fed from the prompt-only state at original positions (the KV of condition 3). 8 parts (jobs 33748738-45), all 76 videos.
| Cell | Answer-time DeltaNet state | 4K window | Evidence KV | Acc |
|---|---|---|---|---|
| 1 (replicate of 0.619) | whole video | yes | stored in stream | 0.617 |
| 3 (replicate of 0.672) | prompt only (fresh) | no | clean | 0.677 |
| A | whole video | yes | clean | 0.639 |
| B | fresh | yes | clean | 0.495 |
| C | whole video | no | clean | 0.648 |
| D | previous video's final state (n=872) | yes | clean | 0.614 |
Paired (video bootstrap): 3-1 +0.060 [+0.035,+0.084]; A-1 +0.022 [+0.000,+0.041]; C-A +0.009 [-0.011,+0.030]; 3-C +0.029 [+0.006,+0.050]; A-3 -0.038 [-0.061,-0.014]; A-D +0.021 [+0.001,+0.040]; B-3 -0.182 [-0.214,-0.147].
By span, A-3: 0-30 s -0.033 (n=658), 30-120 s -0.047 (n=211), 120-600 s -0.048 (n=105).
Reading:
- The 3-1 gain splits into clean encoding of the evidence (+0.022, borderline), removing the window given the whole-video state (+0.009, n.s.) and answering from a fresh instead of the whole-video state when the window is absent (+0.029). lvb_reenc's "it is the state, not positions" holds for positions; "the state" is two parts: the state the evidence is encoded under and the state the question is answered under.
- B is not a window-only test: a fresh state next to window KV computed under the whole-video state is a mismatch and collapses (-0.18); consistent with clearing the state with a store present (-0.035, Trained state).
- Pre-registered kill for "encode clean, answer with the whole-video state + window" (storyline version): A-3 < +0.01 -> KILLED (-0.038); A-1 < +0.03 -> KILLED (+0.022).
- State content: own state beats another video's by +0.021 [+0.001,+0.040]: the whole-video state carries a little content, at the edge of significance.
- Caveat: oracle evidence only. With non-oracle retrieval, whole-video context may still help when evidence is missed; not tested here.

## Localisation step 0: untrained localisers on the 974 re-feed questions (loc_index.py CPU job 33749923, lvb_probe.py jobs 33750441-48, analyze_loc.py, results/loc, results/loc_summary.txt; 2026-10-24)
Units = 16 s chunks; candidates = chunks evicted by question time (mean 245.3 per question); evidence = chunks overlapping [a, b] (mean 3.67). hit@k = at least one evidence chunk in the top k; cover@12 = share of evidence chunks in the top 12 (12 chunks ~ 7.7K tokens).
| Localiser | hit@1 | hit@3 | hit@12 | cover@12 |
|---|---|---|---|---|
| random | 0.013 | 0.047 | 0.161 | 0.055 |
| untrained mean hidden-state index, best layer (L31 input, chunk mean vs question-text mean; lab2 cache) | 0.065 | 0.155 | 0.356 | 0.222 |
| same, layer-8 max over frame pairs | 0.072 | 0.137 | 0.324 | 0.227 |
| yes/no probe, question first, middle frame pair of each chunk (2 frames 320x240, log p(yes) - log p(no)) | 0.189 | 0.320 | 0.528 | 0.324 |
| reference: full-context question attention, evidence-token recall of 8192 chosen tokens (lvb_route3, 884 of these q) | | | | 0.196 (4096: 0.128) |
Probe minus best index: hit@1 +0.124 [+0.093,+0.156]; hit@3 +0.165 [+0.125,+0.206]; hit@12 +0.171 [+0.124,+0.217] (video bootstrap).
Cost: the probe needs one ~200-token forward per stored chunk per question (~245 per question, ~49K tokens, ~1/3 of re-prefilling the hour); the index is free at answer time.
Reading: no untrained localiser reaches the recall a re-read pipeline needs to beat full KV (hit 0.74-0.81 by the reviewers' arithmetic); the probe's hit@12 0.528 is in the range needed to beat equal-byte KV stores (0.38-0.55). The index is ~2x random at hit@3.
Step 1 bar (pre-registered): a trained streaming index must beat the probe's hit@3 0.320 (or match it at a small fraction of its answer-time cost) to be worth a method.


## Text memory pilot (user's screenshot design, 2026-10-24)
Design: 4 s windows / 3 s stride at 2 fps (8 frames, 320x240) verbalised by Qwen3.5-9B into Content + Logic lines (textmem_cap.py; static gate kept 96,838 of 101,260 windows);
ADD / MERGE k / SUPERSEDE k / NOOP decided by the same model as text, candidates = 3 most recent + 3 BGE-M3-nearest live items (textmem_ops.py; Mem0-style two calls instead of one);
storage budget 8192 / 2048 text tokens replayed offline from the unbounded log with eviction policies; Step 4 = online-trained head (<35k params, low-rank similarity + feature weights + low-rank predictor,
reuse BCE + next-window cosine, one clipped SGD step per window on current + 128 replay from a 512 reservoir), retention = EMA of predicted reuse (textmem_qa.py). Qwen3.5-9B reads the notes as text; same letter scoring as lvb_store.
Hypotheses: H1 8k text >= our KV store (later-use 5% + window, 0.494); H2 Step 4 trained - frozen >= +0.02 with CI excluding 0.
Results (1114 MCQ / 76 videos, video bootstrap): full KV 0.597, KV store 0.494, window 0.386; all descriptions unbounded (95k tokens) 0.460; managed unbounded (15k) 0.399;
best 8k (descriptions only, coverage eviction) 0.391: minus KV store -0.102 [-0.137,-0.068], minus window +0.005 [-0.031,+0.043]. Memory operations hurt: managed minus all descriptions (both unbounded) -0.060 [-0.086,-0.033].
Step 4: trained minus frozen +0.005 [-0.011,+0.022] at 8k, +0.001 [-0.022,+0.024] at 2k; it learns its own objective (reuse AUC 0.93 vs 0.85) but QA does not move. Ops: MERGE 78,491, ADD 16,840, SUPERSEDE 1,485, NOOP 22.
Largest losses vs KV store: reasoning (0.433 vs 0.540, unbounded text), temporal grounding, key information retrieval. Check: cached prefix vs single forward agree on 0.980 of predicted letters.
Both hypotheses falsified. Files: textmem/summary.md, textmem/qa/p*.jsonl, textmem/qa/step4_p*.jsonl, analyze_textmem.py.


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

## Evo-2 singular-value renormalisation of the carried DeltaNet state (spec_drift.py / analyze_spec.py, results/spec_drift; lvb_renorm.py / analyze_renorm.py, results/lvb_renorm, results/lvb_renorm_summary.txt; 2026-10-25)
Hypothesis: on long videos the carried state's singular-value profile drifts away from the profile the model saw in training; renormalising it before answering recovers accuracy.
- Step 0 (20 LVBench videos, spectrum of each DeltaNet head state at minutes 2/10/30/60/90). Median spectral distance carried state at 60 min vs at 2 min 0.208 (gate >0.10 passed), but a fresh state started at minute 58 vs fresh at 2 min is already 0.140 (content), carried 60 vs fresh 60 0.123, top-8 values only 0.088. Frobenius norm ratio 60/fresh60 0.997, 60/2 1.001; effective rank 23.8 vs 22.5. The drift is mostly content, not a norm or rank blow-up.
- Step 1 (974 lvb_fact questions; stored evidence KV + window + state): fresh-profile renormalisation minus none +0.005 [-0.010, +0.019]; long-profile control -0.001 [-0.011, +0.008]; norm only -0.012 [-0.027, +0.001]. Own minus other-video state +0.023 [-0.000, +0.048] (none), +0.030 [+0.011, +0.048] (fresh profile). KILLED by the pre-registered criterion. Note: a partial read had shown +0.026; early partial numbers are not reliable.

## Evo-1 answer-time fresh rebuild from stored input embeddings (lvb_rebuild.py / analyze_rebuild.py, results/lvb_rebuild, results/lvb_rebuild_summary.txt; 1114 q, 2026-10-25)
Store post-merger input embeddings (8 KiB/token) instead of KV (32 KiB/token); at answer time re-encode them with a fresh state.
- Stored KV + window + carried state: 2k 0.443, 4k 0.475, 8k 0.506, 12k 0.515. Re-fed 8k embeddings under the carried state 0.503. Fresh rebuild 4k / 8k / 12k: 0.472 / 0.520 / 0.539; fresh window only 0.348 (carried 0.386).
- Equal tokens C8k - A8k +0.013 [-0.015, +0.042] (pre-registered kill: KILLED). Compute-matched C8k - B8k +0.017 [-0.006, +0.039]. Equal bytes C8k - A2k +0.076 [+0.044, +0.110]; dose C12k - C4k +0.066 [+0.045, +0.089].
- Post hoc: video >75 min (n=403) +0.052; evidence >30 min before the question +0.000. The only advantage is storage density (4x tokens per byte), paid for by re-encoding 8-16k tokens per question.

## Interpreter-2-b second-order merged keys (gm_err.py, results/gm_err, logs/gmerr_*; lvb_gm2.py / analyze_gm2.py, results/lvb_gm2, results/lvb_gm2_summary.txt; 2026-10-25)
Groups: within each evicted 16 s chunk, visual tokens, greedy leader in token order, layer-23-input hidden cosine >0.7 (mean group size 3.79). Groups ranked by summed later-use, per-chunk cap 6%, then global top T, T equal to the most-used-token count (equal bytes).
- Step 1 (21 videos, median log-mass error of the group read): A1 0.419, A2 0.459, A3 (GraceKV-style mean key + coherence-scaled count) 0.528, A4 0.540, A5 (second-order: mean +/- principal spread, half count each) 0.251; A5 below A3 on 21/21 videos (median -51%).
- Step 2 (974 q, 76 videos). 1%: window 0.362, most-used tokens 0.433, real representative + count 0.476, GraceKV-style 0.447, second-order 0.438. 2%: most-used 0.459, real representative + count 0.497, GraceKV-style 0.483, second-order 0.465. Second-order - GraceKV-style at 2% -0.017 [-0.034, -0.001]; second-order - most-used +0.006 [-0.015, +0.026]: KILLED (lower mass error does not become QA gain).
- Side result: real representative + count - most-used tokens +0.043 [+0.017, +0.070] (1%) and +0.038 [+0.014, +0.063] (2%). First LVBench confirmation of the grouping result (earlier only NExT-QA splice).

## Evo-3 reflection counter heads (bf_feat.py, bf_count.py, results/bf_count.json; 92 local Breakfast videos, oracle gate; 2026-10-25)
Test exact count 0.298 with step size in [0,2] vs 0.283 in [0,1]; train 0.786 / 0.804 (overfit); learned beta about 1.0 for [0,2]. KILLED; also counting-only, not general (user), dropped.

## Question-answer TTT on self-generated text (lvb_cap.py, lvb_selfqa.py, lvb_ttt.py / analyze_ttt.py, results/lvb_ttt; 1114 q, 76 videos; 2026-10-25)
Self-captions per 16 s chunk and self-generated MCQ per chunk (Qwen3.5-9B itself). LoRA r16 on all MLPs + full-attention q/k/v/o, active only on question tokens. Online: per chunk 1 next-token step on the caption + 2 SFT steps per self-QA; offline: 2 epochs. lr 1e-4, grad clip 1.0 (smoke runs: caption-only next-token LoRA collapsed into a letter bias; lr 5e-4 diverged). Store = 5% later-use tokens (8880 on average).
- Window 0.382; window + store 0.495; + retrieved captions (TF-IDF top 12, ~1.06k tokens) 0.531; + all captions (~21k tokens, exceeds window) 0.546; + online LoRA 0.460; + online LoRA + retrieved 0.501; + offline LoRA 0.504; window + online LoRA 0.380.
- Pre-registered: own - other-video LoRA (with store) +0.015 [-0.021, +0.053] (needs >= +0.03: FAIL); store+LoRA - store -0.035 [-0.065, -0.004] (FAIL); store+LoRA - store+retrieved -0.071 [-0.104, -0.038] (FAIL). KILLED.
- Positive: captions in context help: retrieved +0.036 [+0.011, +0.060]; all +0.051 [+0.024, +0.078]. The semantic channel carries usable information; writing it into a LoRA by backprop does not.
- By type (store | store+LoRA | store+retrieved): key information retrieval 0.645 | 0.533 | 0.678; temporal grounding 0.419 | 0.256 | 0.465; summarisation (n=39) 0.359 | 0.410 | 0.462.
- Diagnosis (301-q interim subset): store 0.458, + own online LoRA 0.415, + other-video LoRA 0.412; answer entropy 0.95 -> 0.33 / 0.29; letter distribution normal. Code: training is closed-book (text only, no window/store in context), while the LoRA changes the projections that read the context.
- Repair test running: lvb_ttt2.py (26 videos, 4 write variants each with other-video control: online all/letter, online MLP-only/letter, online MLP-only/answer-text, offline all/letter; reuses results/ucache).

## Representation analyses (2026-10-25)
1. TTT damage (rep_ttt.py / analyze_rep_ttt.py, results/rep_ttt; 4 videos, 58 q, small sample). Answer-position attention share to the store, base vs own LoRA (MLP + attention): L11 0.390 -> 0.202, L15 0.248 -> 0.202, L23 0.220 -> 0.181; to the window at L23 0.068 -> 0.040; the lost mass goes to the question text. MLP-only LoRA lowers it as much or more (L15 0.135, L19 0.080, L23 0.145) because downstream queries change. Hidden-state cosine to base at the answer position: 0.913 / 0.695 / 0.696 / 0.702 at layers 8 / 16 / 24 / 32 (MLP-only 0.884 / 0.678 / 0.600 / 0.615). Logit lens p(correct): base jumps between layers 20 and 24 (0.262 -> 0.524), with LoRA only to 0.42-0.46; window only stays at 0.38. Store information enters around layers 20-24 and the LoRA weakens exactly that read.
2. Why learned merged memories are content-free (rep_coarse.py, results/rep_coarse; 20 videos, layer 23). Merged keys form about 64 tight t-SNE clusters, each mixing all videos (mean normalised video entropy in a k-means-64 cluster 0.897). The clusters match the builder's 64 probe slots (ARI 0.855 to the nearest-probe index; 0.723 to the per-probe offset). Silhouette by video -0.015 (real tokens -0.022). Share of squared cosine along the global mean: merged values 0.561 vs real values 0.158; merged keys 0.387 vs real 0.293. The key is set by the slot, not by the content, which explains own = other-video for these memories. Figure: tsne_coarse_vs_raw.png.
3. What the grouped store keeps (rep_store.py, results/rep_store; 76 videos, results/ucache). Share of chunks covered: top 1024 most-used 0.900 vs grouped 0.891; top 4096 0.968 vs 0.968. Mean pairwise layer-23 key cosine (redundancy): 1024 0.390 vs 0.334, 4096 0.303 vs 0.276, grouped lower on 76/76 videos. Mean count of top 1024 / 4096 groups 5.79 / 4.61. The grouping gain comes from less within-chunk duplication, not from wider time coverage. Figures: tsne_<video>.png.

## Unified KV design (uni_cache.py, uni_reader.py, analyze_uni.py; results/ucache 44 GB, results/lvb_unified; 2026-10-25, running)
One representation: window + carried state + bounded store of real KV read in place. Store pruned online to the top 8192 entries by later-use (scores fixed at eviction, so this equals the global top); two stores: most-used single tokens (per-chunk cap 5%) and grouped real representatives + count (per-chunk cap 6%); evaluated at 1024/2048/4096/8192 entries. Reader LoRA (r16, full-attention q/k/v/o, question tokens only, KL to full-KV teacher + 0.5 CE), 2 folds by video, trained on grouped 4096 and on tokens 4096. Pre-registered: reader+grouped - base+grouped >= +0.02 and reader(grouped)+grouped - reader(tokens)+tokens >= +0.02; base grouped - base tokens at 4096 >= +0.02. The LVBench-trained future-use scorer was dropped: in the 5% store it was below later-use (0.490 vs 0.504, lvb_fut_summary.csv). Streaming 146 s for a 94-min video; top-4096 groups have mean count 5.3, so with copies the read sees about 4x more entries than stored. Jobs 33763516 / 33763517.

## Question-answer TTT write repair (lvb_ttt2.py / analyze_ttt2.py, results/lvb_ttt2; 26 videos = every third LVBench video, 387 q; other-video control on 20 videos / 299 q; 2026-10-25)
Same captions and self-QA as lvb_ttt; store = most-used tokens from results/ucache (up to 8192). Store alone 0.509 (387 q), window 0.406.
On the 299 q with the control (store 0.498): own / other-video LoRA and the two pre-registered checks (no damage: other - store >= -0.01; content: own - other >= +0.03):
- online, MLP + attention, letter targets: 0.488 / 0.465; no damage -0.033 [-0.093, +0.025] FAIL; content +0.023 [-0.050, +0.092] FAIL.
- online, MLP only, letter targets: 0.478 / 0.498; no damage +0.000 pass; content -0.020 [-0.092, +0.054] FAIL.
- online, MLP only, answer-text targets: 0.518 / 0.492; no damage -0.007 pass; content +0.027 [-0.051, +0.107] FAIL (point estimate below +0.03, CI includes 0). Answer entropy 0.60 (others 0.30-0.35).
- offline 2 epochs, MLP + attention, letter targets: 0.508 / 0.495; no damage -0.003 pass; content +0.013 [-0.043, +0.073] FAIL.
Verdict: the repairs remove the damage (three of four pass the no-damage check) but none shows video-specific content; more than two variants fail the content criterion, so this line stops. Caveat: 20 videos give CIs of about +/-0.07, so an effect of +0.03 cannot be excluded; the full 76-video run (lvb_ttt) gave own - other +0.015 [-0.021, +0.053].
Training loss first / last (mean per video): 1.92 / 0.92, 1.99 / 0.83, 2.77 / 1.56, 1.95 / 0.43; 210-260 s per variant per video.

## Unified KV design: results (uni_cache.py, uni_reader.py, analyze_uni.py, results/lvb_unified; 1114 q, 76 videos, 2 folds by video; 2026-10-25)
Window 4096 + carried state + bounded store of real KV read in place (no re-encoding). Store pruned online to the top 8192 by later-use. Full KV (teacher) 0.601, window 0.386.
- Base model: most-used tokens 1024 / 2048 / 4096 / 8192: 0.426 / 0.450 / 0.475 / 0.505; grouped representatives + count: 0.452 / 0.489 / 0.508 / 0.518. Grouped - tokens: +0.026 [+0.003, +0.051], +0.040 [+0.015, +0.065], +0.033 [+0.008, +0.058], +0.014 [-0.014, +0.039].
- Count: grouped 4096 with count - without +0.024 [+0.005, +0.043]. Grouped store of another video 0.344 (below window): own - other +0.164 [+0.129, +0.199].
- Reader LoRA: trained on grouped, read grouped 4096 0.520 (vs base grouped 4096 +0.012 [-0.013, +0.036]); grouped 8192 0.543; tokens 4096 0.502; window only 0.384. Trained on tokens, read tokens 4096 0.495 (vs base tokens +0.020 [-0.001, +0.042]); grouped 4096 0.522.
- Pre-registered: fixed-capacity replication +0.033 PASS; stacking 1 (reader on top of grouped) +0.012 FAIL; stacking 2 (grouped on top of reader) +0.025 [-0.005, +0.054] (point estimate passes, CI includes 0). The reader and grouping do not stack; the reader's own gain is smaller than in the Route 2 pilot (+0.020 vs +0.038).
- Best: reader + grouped 8192 0.543 = 73% of the window-to-full-KV gap with 8192 stored entries (256 MiB; full KV about 183k tokens). Full design (reader + grouped 4096) - most-used tokens 4096 +0.045 [+0.016, +0.074].
- Read cost: counts are read as copies, so grouped 4096 reads 18,852 entries on average (tokens 4096: 4,092). Bytes are equal; attention reads are not. Base grouped 2048 (10,756 read entries) 0.489 vs tokens 8192 (6,934 entries, more bytes) 0.505.
- Reader validation accuracy was noisy (5 videos, 0.43-0.54 across epochs).
