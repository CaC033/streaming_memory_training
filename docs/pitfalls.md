# Known pitfalls (model, numerics, analysis)

## Qwen3.5 / transformers 5.5.4
- The chat template thinks by default: always `enable_thinking=False`.
- The processor inserts a `<t seconds>` text before every 2-frame group (temporal_patch_size 2): two adjacent frames form one time
  block, so a 1-s chunk is a pair of frames 0.5 s apart. Different timestamp text lengths break left padding in batched prompts.
- Stock Gated DeltaNet ignores the cached recurrent/conv state on multi-token forwards (each chunk would restart from zero).
  `streammem.backbone` patches this; never stream with an unpatched model.
- When concatenating chunk tokens, the first chunk starts with a merged ".<" token (handled in `build_gpu`).
- Answer scoring = max over option letters of logsumexp of the 'X' and ' X' next-token logits after the question suffix.
- Adding a float attention bias needs the SDPA path (flash attention takes no float bias). SDPA scores ~0.006 lower than flash:
  compare only within SDPA. `streammem.reading` uses SDPA for answer passes.
- `streammem.backbone.queries` uses the global CUDA RNG; calling it during answering changes later stream decisions.
- With `--nq 128` the store's query sample covers every token of a chunk, so the seed has no effect and reruns are often identical
  per video; check before calling two runs "independent".
- Some OVO-Bench videos raise decord EOF: `export DECORD_EOF_RETRY_MAX=40960`.

## Analysis
- LVBench paired-difference CIs: bootstrap over videos, not questions.
- Result files may contain re-run rows (`*_d.jsonl`); old `analyze_*.py` take the first row, `evalkit` the last (can differ ~0.2 pt).
  State which one you use.
- A "baseline confidently wrong" subset is selected by the baseline's errors; compare controls on the same subset.
- Re-ordering KV alone changes logits (median 0.125, ~1/88 answers flip): build every reading the same way.
- bf16 logit ties: use the run's own `correct` field.
- `mech51.randspans` (random same-length span) raises on long-evidence LVBench questions; guard it when answering all questions.
- sklearn HistGradientBoosting with OMP_NUM_THREADS=8 hung on a sapphire node: use OMP_NUM_THREADS=1.
