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
