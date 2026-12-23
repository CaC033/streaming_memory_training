# GPU handoff, 2026-12-23: top-priority jobs for the paper deadline

Owner: Bryan (with Claude); job E: Yue (with Claude). Tracking issue: the GitHub issue titled "GPU handoff 2026-12-23" (comment there for every report).
Spartan's queues are too slow before the deadline, so these jobs run on a collaborator's own cluster. Everything needed is in this
repository except the model weights and the LVBench videos. Each job uses the same code, seeds and video split as the Spartan runs, so
its outputs merge with the parts already done there. Results come back through this repository (§6).

## 0. Instructions for the agent executing this file
- Read `AGENTS.md` §7 (code rules) once. You **only create files**: outputs under `results/` and, for returning them, the results
  branch of §6. Do not edit any script, `experiments/*.md`, `experiments/ledger.csv` or `experiments/RUNNING.md`: Bryan's side updates
  the records.
- Run jobs in this order: **A → B → C → D → E**. Job C is approved (Bryan and Yue, 2026-12-24). Job D is also queued on Spartan
  (estimated start 2027-01-04): if your GPUs are busy, D may be left to Spartan; say so in the issue.
- For every job: smoke first; start the full job only if the smoke passes (rules in each section). After each smoke and after each
  finished job, push the outputs (§6) and post a short comment in the tracking issue (template in §6).
- Stop and comment in the issue (do not work around it) if: a smoke fails, any process exits with code 3, an import or file error
  appears, or a job needs more than twice its estimated GPU-hours.
- If a process dies (preemption, node failure), rerun the same command: every script resumes from the files it has already written.

| Job | What it gives the paper | Priority | GPU-hours (est.) | Videos |
|---|---|---|---|---|
| **A** | 9B main table on LVBench (ovo-161): Later-Use Memory vs Random / Recent / DeltaS, another video's memory, question only | **Must** | ~21 H100 / ~29 A100 | 65 |
| **B** | Cost of scoring per chunk: time and peak memory, full KV vs Later-Use Memory vs DeltaS, 2B and 9B (ovo-164) | **Must** | ~2–4 (80 GB GPU) | 5 |
| **C** | 9B: current score vs score on arrival vs never-frozen running sum (H2O-style) (ovo-163) | High | ~27 | 103 |
| **D** | Salience-weighted votes on 9B, remaining parts (ovo-173); Spartan is the fallback | High | ~15 H100 / ~25 A100 | 59 |
| **E** | Gemma 4 E4B: does the two-pass read also work on a second model family? Our store vs a random store (Yue) | Medium | ~15–18 | 103 |

Scripts were reviewed before this handoff (`experiments/ovo_bench/reviews/161k_review.md`, `163_164_review.md`); A and D also ran on
Spartan already. Job E was reviewed (`reviews/gemma3r_review.md`) but has **not run on a GPU yet**: its smoke matters most.

## 1. Setup (once)

**GPU.** One GPU per process. 40 GB is enough for A, C, D and E (peak allocated 21.4 GB on 9B; 23.3 GB in an earlier Gemma run); 80 GB (A100-80GB or H100) preferred, and
**required for job B**. Mixed GPU types are fine for A, C, D and E (each video's streams run in one process, so comparisons stay paired);
job B runs on one GPU type with nothing else on that GPU.

**Environment** (versions used on Spartan; keep them):
```
python 3.10
torch==2.10.0+cu128  torchvision==0.25.0+cu128  triton==3.6.0
transformers==5.5.4  accelerate==1.13.0  safetensors==0.7.0
flash_attn==2.8.3  flash-linear-attention==0.5.2  fla-core==0.5.2
decord==0.6.0  av==13.1.0  numpy==1.26.3  einops==0.8.0  qwen-vl-utils==0.0.14
```
If `flash-linear-attention` cannot be installed, the repo has a copy: `export PYTHONPATH=$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib`.

**Code.** This repository, branch `dev` (the commit that contains this file or later).
**About the folder name:** all scripts are in `experiments/ovo_bench/`, but every job here runs on **LVBench**. The name is left over from the
project's first experiments; OVO-Bench is not used and does not need to be downloaded.

**Models** (Hugging Face): `Qwen/Qwen3.5-9B` (about 19 GB) for jobs A–D; `Qwen/Qwen3.5-2B` in addition for job B;
`google/gemma-4-E4B-it` for job E only (folder in `GEMMA_MODEL`, §5b). The Qwen scripts load
them with `attn_implementation='flash_attention_2'` from the folder in `MEMC_MODEL`.

**Videos.** LVBench videos, file names `<youtube id>.mp4`. Needed: `tasks/GPU_HANDOFF_2026-12-23_data/videos_needed_jobs_A_D.txt`
(85 videos, 47 GB; jobs A, B, D) and, for jobs C and E, `videos_needed_all103.txt` (all 103, 58 GB). If you cannot obtain them, comment in
the issue and Bryan will arrange a copy.

**Data files** (in this repo, `tasks/GPU_HANDOFF_2026-12-23_data/`):
```
export SMT_ROOT=/path/to/this/repo
H=$SMT_ROOT/tasks/GPU_HANDOFF_2026-12-23_data
mkdir -p $SMT_ROOT/experiments/ovo_bench/data
sed "s#__VIDEO_DIR__#/path/to/lvbench_videos#g" $H/lvb_full_stream.template.jsonl > $SMT_ROOT/experiments/ovo_bench/data/lvb_full_stream.jsonl
cp $H/r47_seed_index.json $SMT_ROOT/experiments/ovo_bench/r47_seed_index.json
```
Check: `grep -c '"video": "/path/to/lvbench_videos/' $SMT_ROOT/experiments/ovo_bench/data/lvb_full_stream.jsonl` must print 1549,
and every video path in it that your jobs need must exist. `parts_and_videos.json` lists the videos of each part (for checking only;
the scripts compute it themselves).

**Environment variables** (every run):
```
export SMT_ROOT=/path/to/this/repo
export MEMC_MODEL=/path/to/Qwen3.5-9B
export PYTHONPATH=            # empty when flash-linear-attention is installed in the env
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/tmp/triton_$$
cd $SMT_ROOT/experiments/ovo_bench
```
Keep each process's output: `python ... > <logdir>/<name>.out 2>&1`.

## 2. Job A — ovo-161, parts 11–31 (Must; part 10 finished on Spartan 2026-12-23)

Script `m161.py` (it ran parts 0–7 on Spartan; parts 8–9 ran with `m161k.py`, which gives the same answers plus memory snapshots,
no longer needed).
```
mkdir -p results/r161/logs results/r161_smoke
python m161.py --smoke 3 --outdir results/r161_smoke/lvb > results/r161_smoke/smoke.out 2>&1; echo "exit $?"
```
Smoke pass = exit 0 and a line `CHECK {... "pass": true ...}` (about 15 min).
Full run, one process per part, any order, in parallel across GPUs:
```
python m161.py --part P --nparts 32 > results/r161/logs/m161_P.out 2>&1      # for P in 11 .. 31
```
About 1.0 h per part on H100, 1.45 h on A100. A part is done when its log ends with `ALL_DONE161` and exit code 0.
Return: `results/r161/lvb/` (all `.jsonl`, `.other.jsonl`, `.store.npz`) and `results/r161/logs/`. Not `results/r161/donor/` (temporary).

## 3. Job B — ovo-164, cost of scoring (Must)

Same GPU type for all four commands, 80 GB, nothing else running on it. Note the GPU model in the issue.
```
mkdir -p results/r164_logs
MEMC_MODEL=/path/to/Qwen3.5-2B python m164.py --smoke 1 --outdir results/r164_smoke/2B > results/r164_logs/smoke_2B.out 2>&1
MEMC_MODEL=/path/to/Qwen3.5-2B python m164.py --outdir results/r164/2B > results/r164_logs/run_2B.out 2>&1
MEMC_MODEL=/path/to/Qwen3.5-9B python m164.py --smoke 1 --outdir results/r164_smoke/9B > results/r164_logs/smoke_9B.out 2>&1
MEMC_MODEL=/path/to/Qwen3.5-9B python m164.py --outdir results/r164/9B > results/r164_logs/run_9B.out 2>&1
```
Smoke pass = exit 0 and one `<video>.json` in the smoke folder. Done = log ends with `ALL_DONE164`, 5 `.json` files per model.
An out-of-memory error on the longest video means the GPU is too small (full KV holds about 0.85 M tokens on 9B): comment in the issue.
No need to discard the first chunks: the analysis drops them. Return: `results/r164/` and `results/r164_logs/`.

## 4. Job D — ovo-173, parts 19–39 (High; run after job C)

```
mkdir -p results/r173/logs results/r173_smoke
python m173.py --smoke 1 --outdir results/r173_smoke/lvb --mode seq > results/r173_smoke/smoke.out 2>&1; echo "exit $?"
```
Smoke pass = exit 0 and `CHECK {... "pass": true ...}` (the smoke also times a batched mode; ignore `BATCH_OK`, the full run uses `seq`).
```
python m173.py --part P --nparts 40 --mode seq > results/r173/logs/m173_P.out 2>&1      # for P in 19 .. 39
```
About 0.65 h per part on H100. Done = log ends with `ALL_DONE173`, exit 0. Return: `results/r173/lvb/` and `results/r173/logs/`.

## 5. Job C — ovo-163, 9B arrival and running-sum check (High; approved 2026-12-24, run after job B)

Three streams in one process per video: current score (`base`), score on arrival only (`arrival`) and the H2O-style running sum that
is never frozen (`sum`, added 2026-12-24 by Bryan). All must run in the same
process: the comparison is paired per video, and the current score is not taken from the Spartan run. Needs all 103 videos.
```
mkdir -p results/r163/logs results/r163_smoke
python m163.py --smoke 3 --vars base,arrival,sum --outdir results/r163_smoke/lvb > results/r163_smoke/smoke.out 2>&1; echo "exit $?"
python m163.py --part P --nparts 32 --vars base,arrival,sum > results/r163/logs/m163_P.out 2>&1      # for P in 0 .. 31
```
Smoke pass = exit 0 and `CHECK {... "pass": true, "w_inf_eq_sum": true ...}`. In the full run each part's first video prints a `CHECK`
line with `"w_inf_eq_sum": "smoke only"`; exit code 3 = a failed check. About 0.9 h per part on H100. Done = `ALL_DONE163`, exit 0.
Return: `results/r163/lvb/` and `results/r163/logs/`.

## 5b. Job E — Gemma 4 E4B, two-pass read (Medium; Yue)

What it tests: the question is read twice; the second read is biased towards the stored seconds the question attended to in the first. It
adds +1.6 points on Qwen3.5-9B (ovo-175; the read is `bayes_kl_gated` of [PR 14](https://github.com/RenaGao/streaming_memory_training/pull/14)). Does
it also help on Gemma 4 with the same constants, and more on our store than on a random store? Script `gemma3r.py`; both stores (`ours`, `rand`)
run in one process per video, and every question is answered on both with these reads:

| Read | What it does |
|---|---|
| plain | normal read, the baseline |
| `raw` | second read biased by the question's own attention |
| `raw_nogate` | `raw` without the KL gate |
| `sub` | the attention to the template tokens is projected out first |
| `sub_ts` | `sub` + timestamp rule = PR 14 as shipped |
| `other` | bias taken from another question of the same video (control: must not help) |

Code (all in this repository, branch `dev`; `git clone -b dev https://github.com/RenaGao/streaming_memory_training.git` gets everything):
- [`experiments/ovo_bench/gemma3r.py`](../experiments/ovo_bench/gemma3r.py): runs the experiment on LVBench (the folder name is historical; one file, imports nothing else from the repo)
- [`experiments/ovo_bench/an_gemma3r.py`](../experiments/ovo_bench/an_gemma3r.py): prints the result tables
- [`tasks/T001_data/qsel51.json`](T001_data/qsel51.json) and [`lvb_full_stream.template.jsonl`](GPU_HANDOFF_2026-12-23_data/lvb_full_stream.template.jsonl): video list and questions

Extra setup (environment and data as in §1; `flash_attn`, `triton` and `flash-linear-attention` are not used by this job):
```
export GEMMA_MODEL=/path/to/gemma-4-E4B-it
cp $SMT_ROOT/tasks/T001_data/qsel51.json $SMT_ROOT/experiments/ovo_bench/data/      # list of the 20-video subset
mkdir -p results/rg3/logs
```
Smoke (2 videos, first 300 s, about 10 min):
```
python gemma3r.py --part 0 --nparts 10 --maxsec 300 --outdir results/rg3/smoke > results/rg3/logs/smoke.out 2>&1; echo "exit $?"
```
Smoke pass = exit 0, a line `CHECK_READ {... "pass": true}` and `ALL_DONE_GEMMA3R`. Accuracy from the smoke means nothing.
20-video subset (about 2–3 GPU-h), then the full set (about 12–15 GPU-h); no need to wait for an answer in between:
```
python gemma3r.py --part P --nparts 5 --outdir results/rg3/lvb20 > results/rg3/logs/sub_P.out 2>&1                    # for P in 0 .. 4
python an_gemma3r.py results/rg3/lvb20 > results/rg3/logs/an_lvb20.out                                                # 20 .jsonl files
python gemma3r.py --vset all --part P --nparts 26 --outdir results/rg3/lvb_full > results/rg3/logs/full_P.out 2>&1    # for P in 0 .. 25
python an_gemma3r.py results/rg3/lvb_full > results/rg3/logs/an_full.out                                              # 103 .jsonl files
```
A part is done when its log ends with `ALL_DONE_GEMMA3R` and exit code 0. Exit code 3 = a failed check: stop and comment. Exit code 4
(`NOT FINISHED`) = some videos of the part have no result, usually out of memory: run the part again on an 80 GB GPU.
Paste the tables of `an_lvb20.out` and `an_full.out` in the issue. Return: `results/rg3/lvb20/`, `results/rg3/lvb_full/`, `results/rg3/smoke/`
and `results/rg3/logs/`.

How the result is read (written before any run; full set only, `raw - plain`, mean of the 4 option orders, video-level 95% CI):
| Outcome | Meaning |
|---|---|
| gain on our store, and larger than on the random store (both CIs above 0) | the read transfers and suits our memory: discuss as an add-on, confirm on Video-MME |
| gain on either store, no clear difference between them | the read transfers, but any baseline can use it: at most a side note |
| no CI above 0 | no measurable gain on Gemma: do not call the read cross-model |

## 6. Returning results and reporting

**Results branch.** Push outputs to the branch `handoff-results-2026-12-23` (create it from `dev`; never merge it into `dev`), under
`handoff_results/<job>/` with the folder structure kept, e.g. `handoff_results/A/r161/lvb/<video>.jsonl`,
`handoff_results/A/r161/logs/m161_10.out`, `handoff_results/A/smoke/...`. Outputs are git-ignored (`*.jsonl`, `*.npz`, `*.out`), so add
them with `git add -f handoff_results/`. Push after each smoke and each finished job; partial pushes during a long job are welcome.
Expected sizes: A ≈ 20 MB, B < 5 MB, C ≈ 25 MB, D ≈ 10 MB, E < 20 MB.

**Issue comment template** (after each smoke and each finished job):
```
Job <A|B|C|D|E> — <smoke|full run> — <passed|failed|in progress>
GPU: <model, memory>; GPU-hours used: <n>
Parts done: <list> / failed or rerun: <list>
CHECK line(s): <paste the CHECK line of the smoke or of each part's first video>
Pushed: handoff-results-2026-12-23 @ <commit>
Problems: <none | description + log excerpt>
```

## 7. Bryan's side (not for the executing agent)
- When job A or D starts, cancel the same parts on Spartan (A: job 37038612 parts 11–31; D: job 36922908 parts 19–39).
- Copy each finished job from the results branch into the Spartan result folders; Claude checks every file (CHECK lines in the video
  rows, counts per part) before any analysis, then writes the reports, ledger rows and RUNNING.md updates.
- Job E: Yue's side copies the results, checks them and writes the report, ledger row and RUNNING.md update.
