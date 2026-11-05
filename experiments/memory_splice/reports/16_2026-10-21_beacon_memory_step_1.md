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
