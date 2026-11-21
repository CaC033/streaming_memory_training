# Streaming memory for long videos (InteractionMEM-TTT)

Bounded, question-agnostic, online memory for streaming long-video QA on a frozen Qwen3.5 model (Qwen3.5-2B since ovo-100;
Qwen3.5-9B before). Frames are seen once, in order; what to keep is decided before any question arrives; storage is fixed and
does not grow with video length. Storage = a detail store of real visual KV entries + a WeMM segment path (one vector per 30 s,
written as soft-token KV entries into a small section).

**New agent or collaborator: start with [`docs/HANDOFF.md`](docs/HANDOFF.md)** (current system, experiment timeline, how to
run on any machine, data and code map, open items), then read [`AGENTS.md`](AGENTS.md) (binding working rules).

## Where things are
- Tasks for other agents (self-contained briefs): [`tasks/README.md`](tasks/README.md).
- Records: `experiments/ledger.csv` (one row per experiment), `experiments/RUNNING.md` (in-flight work),
  `experiments/<dir>/reports/NN_*.md` (one frozen report per experiment), `experiments/{SYNTHESIS,STATE,DESIGN,INDEX}.md`,
  `closed.md`, `superseded.md` (these last ones were written for the 9B line, up to 2026-11-05).
- Paper table → script, analysis output and report: [`docs/PAPER_CODE_MAP.md`](docs/PAPER_CODE_MAP.md) (ACL draft as of 2026-11-21).
- Code that jobs run: `experiments/ovo_bench/*.py` (current line: `m100lib.py` … `m154g.py`; older code map in HANDOFF),
  `experiments/memory_splice/memc*.py` (model loading). `streammem/` and `scripts/` are a cleaner, not yet verified copy of the
  9B pipeline that no job uses.
- Cluster notes: `docs/spartan.md`, `docs/pitfalls.md`; Spartan SLURM specifics for the 2B line: HANDOFF Appendix A.
- Data, per-question results, logs and weights are not in git; on Spartan they sit at the same relative paths under
  `/data/gpfs/projects/punim2888/InteractionMEM-TTT/` (sizes and what to copy: HANDOFF §e.6).
