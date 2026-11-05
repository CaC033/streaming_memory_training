# Streaming memory for long videos (InteractionMEM-TTT)

Bounded, question-agnostic, online memory for streaming long-video QA on a frozen **Qwen3.5-9B**. Frames are seen once, in
order; what to keep is decided before any question arrives; total storage is fixed and does not grow with video length. The goal
is to approach the accuracy of keeping every KV entry ("full KV").

**Agents and collaborators: read [`AGENTS.md`](AGENTS.md) first.** It defines the session start order, the experiment
lifecycle, the record files, and how two people share them through git.

## Where things stand
The current state is always in [`experiments/STATE.md`](experiments/STATE.md) and the current conclusions, each with its ledger
id, in [`experiments/SYNTHESIS.md`](experiments/SYNTHESIS.md). Snapshot at the time of this commit (LVBench, all 1,549 questions,
8,192 KV entries per full-attention layer, from STATE.md of 2026-11-05):

| System | Accuracy |
|---|---|
| Full KV (upper reference, unbounded) | 59.3 |
| Per-(layer, KV head) retention, old entries only in layers 3/7/11/15, same total entries (ovo-70) | 56.4 |
| Detail store A (shared retention by later-use + similarity grouping) | 54.3–54.4 |

## Layout
```
AGENTS.md / CLAUDE.md     rules for agents (CLAUDE.md just imports AGENTS.md)
streammem/                current pipeline as a package
  paths.py                all locations (env STREAMMEM_ROOT, STREAMMEM_MODEL; Spartan defaults)
  backbone.py             model load, Gated DeltaNet chunk-state patch, chunked forward, letter scoring
  video.py                2 fps / 1-s chunk input building (98-112 visual tokens per chunk), question files
  passes.py               prefill, answer pass with capture/patch hooks, attention mass per segment
  stores.py               detail store A; per-(layer, KV head) retention with per-layer capacity factors
  reading.py              answer pass recording attention shares on prefix / old store / recent / evidence
scripts/
  stream_eval.py          full KV / recent window / random / store A / DeltaS reproduction (port of ovo_stream4.py)
  perhead_eval.py         store A vs per-head retention modes on LVBench (port of m70.py)
  slurm/gpu_job.slurm     job template with the cluster rules
  smoke/                  bit-for-bit equivalence test of the package vs the archived scripts
experiments/              records + every experiment script exactly as it was run
  DESIGN.md SYNTHESIS.md STATE.md INDEX.md RUNNING.md closed.md superseded.md ledger.csv EVAL_STREAMING.md
  tools/                  check_records.py, check_loop.py, evalkit.py, gpu_hours.py, split_report.py
  ovo_bench/              main line since 2026-10-27 (mainstream DeltaS-aligned setting); reports/NN_*.md
  memory_splice/          earlier main line (ms-01..ms-66)
  lvu_oracle_ecbench/ malow_control/ toy_*/ pilot_locomo/   earlier studies
docs/spartan.md           cluster layout, environments, SLURM rules
docs/pitfalls.md          model, numerics and analysis pitfalls
```
Data, per-question results, logs and weights are not in git; on Spartan they sit at the same relative paths under
`/data/gpfs/projects/punim2888/InteractionMEM-TTT/`.

## Running
On Spartan (see `docs/spartan.md` for the environment):
```bash
ROOT=/data/gpfs/projects/punim2888/InteractionMEM-TTT
PY=/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python
export PYTHONPATH=$ROOT/experiments/lvu_oracle_ecbench/pylib:$ROOT
# detail store A on one LVBench video (smoke paths must contain "smoke")
$PY scripts/stream_eval.py --cond store --qfile data/lvb_full_stream.jsonl --prompt ours --align end \
    --videos=iA_69g87Ilw --out runs/smoke_store/store_smoke.jsonl
# store A vs per-head retention (B0 even split, B1 = late-layer budget moved to early layers), shortest video, 3 questions
$PY scripts/perhead_eval.py --smoke 3 --modes B0,B1 --outdir runs/smoke_perhead
```
Elsewhere: set `STREAMMEM_ROOT` (a copy of the data layout) and `STREAMMEM_MODEL` (Qwen3.5-9B checkpoint).
Requirements: torch with CUDA, transformers 5.5.4, flash-attn, decord.

## Status of the package (not yet verified)
`streammem/` and the two entry scripts were moved from the archived scripts with only imports, paths and globals-to-arguments
changed, but they have **not yet been run**. Before using them for new numbers, run `scripts/smoke/equiv.slurm` once: it runs the
archived `m70.py` / `ovo_stream4.py` and the package scripts on the same video in one job and compares every option score,
attention share and coverage value (`EQUIV PASS` expected). Until then, the archived scripts under `experiments/` are the reference.
