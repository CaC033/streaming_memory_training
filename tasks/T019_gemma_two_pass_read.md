# T019 — Does the two-pass read also work on Gemma 4? (code ready, needs a runner)

Status: **Incomplete** (code reviewed, not yet run on a GPU) · Priority: **Medium** · Category: **LC6 question-time read** · Owner: open
Asked for by Yue, 2026-12-23. Evaluation only, no training. The read comes from [PR 14](https://github.com/RenaGao/streaming_memory_training/pull/14) (`bayes_kl_gated`).

## 1. What this experiment asks
The read works in two passes. Pass 1 reads the question normally and records which stored seconds the question attends to. Pass 2 answers again
with a bias towards those seconds. On Qwen3.5-9B it adds +1.6 points on LVBench (ovo-175). Does it also help on a second model family, Gemma 4 E4B,
with the same constants (nothing tuned)?

Each video is streamed twice in one process: once with our store (`ours`, Later-Use Memory) and once with a random store of the same size (`rand`).
Every question is answered on both stores with these reads:

| Read | What it does |
|---|---|
| plain | normal read, the baseline |
| `raw` | second pass biased by the question's own attention |
| `raw_nogate` | `raw` without the KL gate: does the gate matter? |
| `sub` | the attention to the template tokens is projected out first |
| `sub_ts` | `sub` + timestamp rule = PR 14 as shipped |
| `other` | bias taken from another question of the same video (control: must not help) |

Setting: LVBench, 1 frame per second, question at the video end, 4 cyclic option orders, 8,192 stored entries per layer and KV head.

## 2. How to run it
All setup and commands are in one place: **Job E in [GPU_HANDOFF_2026-12-23.md](GPU_HANDOFF_2026-12-23.md)** (section 1 for the setup, section 5b for
the commands, section 6 for sending results back). Plain `python`, no cluster scripts. Smoke about 10 min, 20-video subset about 2-3 GPU-hours,
full LVBench about 12-15 GPU-hours.

## 3. How the result is read (written before any run)
`an_gemma3r.py` prints accuracy per store and read, each read minus plain with a video-level 95% CI, and the gain on our store minus the gain on
the random store. Full set only, `raw - plain`, mean of the 4 option orders:

| Outcome | Meaning | Next |
|---|---|---|
| gain on our store (CI above 0), and larger than on the random store (CI above 0) | transfers, and suits our memory | discuss as an add-on; confirm on Video-MME |
| gain on either store, difference between them includes 0 | transfers, as a read any baseline can use | at most a side note; every baseline gets it too |
| no CI above 0 | no measurable gain on Gemma | do not call the read cross-model |

`other` should be at or below plain. The rules use `raw` because the projection added nothing on Qwen3.5-9B.

## 4. Notes
- Only `gemma3r.py`, `an_gemma3r.py` and the two question files are needed. `gemma3r.py` is built by `mk_gemma3r.py` from `gemma2b.py` + `gemma3r_new.py`.
- The PR's depth rule picks layers 17 and 23 on Gemma. Layers 29 / 35 / 41 reuse layer 23's keys and values, so they get layer 23's bias. Hiding
  layer 23's store cost nothing in ovo-176, so layer 23 may be a weak pointer.
- Review: `experiments/ovo_bench/reviews/gemma3r_review.md`.
