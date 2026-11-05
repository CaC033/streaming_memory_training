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
