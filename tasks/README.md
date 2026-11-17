# Tasks

Self-contained task descriptions that can be handed to another agent. Each task file states the goal, exact settings, data, commands,
resources, deliverables and the questions the user must decide first. Background: [`docs/HANDOFF.md`](../docs/HANDOFF.md); rules:
[`AGENTS.md`](../AGENTS.md). When you take a task, put your name under "owner", set status to `claimed`, and claim an experiment id in
`experiments/RUNNING.md`; when done, set status to `done` and add the ledger id.

| id | title | status | owner | file |
|---|---|---|---|---|
| T001 | Full LVBench (103 videos, 1,549 q): Qwen3.5-0.8B / 2B / 4B run, 9B from existing results — full KV vs B1-like bounded store | done (ovo-115) | Codex | [T001_lvbench_full_kv_vs_b1_four_sizes.md](T001_lvbench_full_kv_vs_b1_four_sizes.md) (data: `T001_data/`) |
| T002 | Stage-1 projector on all 378 Vript training streams (ovo-125 B2 recipe, both loss weights 1); GPU deadline 2026-11-18 | done (ovo-135; local artifacts verified) | Codex | [T002_vript_stage1_projector_full.md](T002_vript_stage1_projector_full.md) (code: `T002_code/`; data: Google Drive `streaming_memory_T002_vript_stage1/`) |
