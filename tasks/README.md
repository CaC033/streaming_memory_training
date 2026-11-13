# Tasks

Self-contained task descriptions that can be handed to another agent. Each task file states the goal, exact settings, data, commands,
resources, deliverables and the questions the user must decide first. Background: [`docs/HANDOFF.md`](../docs/HANDOFF.md); rules:
[`AGENTS.md`](../AGENTS.md). When you take a task, put your name under "owner", set status to `claimed`, and claim an experiment id in
`experiments/RUNNING.md`; when done, set status to `done` and add the ledger id.

| id | title | status | owner | file |
|---|---|---|---|---|
| T001 | Full LVBench (103 videos, 1,549 q): Qwen3.5-0.8B / 2B / 4B run, 9B from existing results — full KV vs B1-like bounded store | ready / awaiting budget approval (user decisions 2026-11-13 in §10) | | [T001_lvbench_full_kv_vs_b1_four_sizes.md](T001_lvbench_full_kv_vs_b1_four_sizes.md) (data: `T001_data/`) |
