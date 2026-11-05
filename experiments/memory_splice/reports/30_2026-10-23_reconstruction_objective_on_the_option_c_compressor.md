## Reconstruction objective on the Option C compressor (train_c7.py, results/evm_rec16 / evm_rec64, 2026-10-23)
QA distillation + per-unit loss: relative attention-output error (own-token + future probes vs raw KV of member chunks) + 0.02 x squared log-mass error; init c6_time, fixed-time routing, detail dropout 0.5, 800 samples. Training: unit error 0.97 -> 0.54 / 0.53, log-mass error 74 -> 11-13, key gain 1.10-1.17.
- eval unit error: rec16 0.593 (QA-only 0.937), rec64 0.586 (QA-only 1.033).
- QA unchanged: rec16 minus m16 (memory + raw 512) +0.008 [-0.011, +0.028]; rec64 minus m64 +0.002; memory alone +0.004 / +0.017.
- fixed total 576: memory + raw minus raw 576: rec16 -0.013, rec64 -0.031 [-0.063, -0.000]; with all evidence details removed: +0.042 / +0.052; own minus other video +0.017 / +0.032 [+0.013, +0.050].
- Conclusion: units became much more specific in attention-output space, but this does not change answers; per token, raw details remain worth more whenever they exist. rec64 on 280 of 300 questions.
