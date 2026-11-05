## Larger general units at a fixed total budget of 576 tokens (train_c4.py --m 64/128, eval_m.py, analyze_evm.py, results/evm_*, 2026-10-23)
m64 / m128: queries tiled from c6_time (noise 0.02), learned key gain for memory tokens, fixed-time routing, raw cap 320 / 64 in training, detail dropout 0.5, 800 samples.
- unit error on the details of the chunk written into it: m16 0.937, m64 1.033, m128 1.031 -> more tokens per unit did NOT make units more specific.
- memory alone: 0.604 / 0.589 / 0.576 (window 0.54). memory + raw minus raw 576 (same total): -0.014 / -0.023 / -0.082 [-0.122, -0.045].
- all evidence details removed: memory + raw minus raw 576 without evidence: +0.042 / +0.042 / +0.025; own minus other video +0.019 / +0.017 / +0.023.
- Conclusion: capacity is not the bottleneck; with single-question distillation the compressor stays coarse. Trading raw details for general tokens costs accuracy when details are available. m64 numbers on 280 of 300 questions.
