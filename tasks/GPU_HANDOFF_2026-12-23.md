# GPU handoff: three evaluation jobs on LVBench (runbook)

This file is a complete runbook for running three GPU jobs and returning their outputs. It is written to be executed by a coding agent
with a human operator. Everything needed is in this repository (branch `dev`), except the model weights and the LVBench videos.

**Report progress** in the tracking issue [#20 "GPU handoff 2026-12-23"](https://github.com/RenaGao/streaming_memory_training/issues/20) (template in §7; its checklist mirrors this file).

## 0. Rules for the executing agent

1. **Follow this file only.** The repository's `AGENTS.md` / `CLAUDE.md` describe the research team's internal workflow (experiment
   ids, `RUNNING.md` rows, ledger, reports). None of that applies here: do not create experiment ids, reports or ledger rows, and do not
   edit `RUNNING.md`, `experiments/*.md`, `experiments/ledger.csv` or `tasks/`.
2. **Do not change any code.** Run the scripts exactly as given. If something fails, stop and report it (§7); do not patch around it.
3. **You only create files**: outputs under `experiments/ovo_bench/results/` and, to return them, commits on the results branch (§6).
4. **Smoke first.** Every job starts with a short smoke run. Start the full run only if the smoke passes (criteria in each job).
5. **Stop and report** if: a smoke fails, any process exits with a non-zero code you cannot resolve by simply rerunning (exit code 3 =
   a built-in correctness check failed: never rerun past it), an import or file-not-found error appears, or a job needs more than twice
   its estimated GPU-hours.
6. **Resuming is safe.** Every script writes one output file per video and skips videos already done. After a crash, preemption or
   out-of-memory error, rerun the same command.
7. Keep every process's log (`> <log> 2>&1`); logs are part of the returned results.

## 1. The jobs

| Job | Model | What it runs | Priority | GPU-hours (est.) | Videos |
|---|---|---|---|---|---|
| **1** | Qwen3.5-9B | Main comparison: our memory vs random / recent / DeltaS memories, another video's memory, question only (`m161.py`, parts 11–31 of 32) | **Highest** | ~21 on H100, ~29 on A100 | 65 |
| **2** | Qwen3.5-9B | Five ways of weighting the memory score (`m173.py`, parts 19–39 of 40) | High | ~14 on H100, ~25 on A100 | 59 |
| **3** | Gemma 4 E4B | Two-pass question read on two memories (`gemma3r.py`; 20-video subset, then all 103 videos) | Medium | ~15–18 | 103 |

Run them in this order when GPUs are scarce (1, then 2, then 3); with enough GPUs they can run in parallel. If you can only do part of
the work, do Job 1 and say so in the issue. Parts are independent processes: run as many in parallel as you have GPUs.

The part numbers are fixed: the other parts of Jobs 1 and 2 were run elsewhere with the same code, seeds and video split, and your outputs
are merged with them. Use exactly the part numbers and `--nparts` values given.

## 2. Setup (once)

### 2.1 Hardware
- One GPU per process. **40 GB is enough** for all jobs (peak ≈ 21 GB for Qwen3.5-9B, ≈ 23 GB for Gemma 4 E4B); 80 GB cards
  (A100 80GB, H100) are faster. Mixed GPU types are fine.
- **CPU RAM: request 120 GB per process.** Each video is decoded into memory in full (measured peak 93 GB for Job 1). Disk: ≈ 60 GB
  for videos, ≈ 35 GB for models, < 100 MB of outputs.

### 2.2 Code
```bash
git clone -b dev https://github.com/RenaGao/streaming_memory_training.git
cd streaming_memory_training
export SMT_ROOT=$PWD
```
All scripts live in `experiments/ovo_bench/` (the folder name is historical: every job here runs on **LVBench**; OVO-Bench is not used).
Run every command of §3–§5 from that folder. For Job 3, run `gemma3r.py` (not `gemma3r_new.py`, which is a build fragment).

### 2.3 Python environment (Python 3.10; keep these versions)
```bash
pip install torch==2.10.0 torchvision==0.25.0 triton==3.6.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.5.4 accelerate==1.13.0 safetensors==0.7.0 numpy==1.26.3 einops==0.8.0 \
            decord==0.6.0 av==13.1.0 qwen-vl-utils==0.0.14 flash-linear-attention==0.5.2 fla-core==0.5.2
pip install flash-attn==2.8.3 --no-build-isolation
```
- `flash-attn` must match the installed torch / CUDA; a prebuilt wheel for torch 2.10 + cu128 is the easiest route.
- If `flash-linear-attention` cannot be installed, use the copy in the repository: `export PYTHONPATH=$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib`
  (otherwise keep `PYTHONPATH` empty).
- Check: `python -c "import torch, transformers, flash_attn, fla, decord; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"`
  must print `2.10.0+cu128 5.5.4 True`.

### 2.4 Models (Hugging Face)
| Model | For | Size | Note |
|---|---|---|---|
| `Qwen/Qwen3.5-9B` | Jobs 1, 2 | ≈ 19 GB | |
| `google/gemma-4-E4B-it` | Job 3 | | if the model page asks you to accept a licence, do so with your Hugging Face account first (and pass a token to the download) |

```bash
huggingface-cli download Qwen/Qwen3.5-9B --local-dir /path/to/models/Qwen3.5-9B
huggingface-cli download google/gemma-4-E4B-it --local-dir /path/to/models/gemma-4-E4B-it
```

### 2.5 Videos (LVBench)
- File names are `<youtube id>.mp4`, all in one folder (below: `/path/to/lvbench_videos`).
- Jobs 1 and 2 need the videos in `tasks/GPU_HANDOFF_2026-12-23_data/videos_needed_jobs_A_D.txt` (85 files, 47 GB; a few in the list
  are not used, which is harmless). Job 3 needs all 103 in `videos_needed_all103.txt` (58 GB). Each line of these lists is a file name, optionally followed by a tab
  and its size in bytes.
- If you do not have them, say so in the issue before starting: the team will provide a copy.
- Check that none is missing:
```bash
cd $SMT_ROOT/tasks/GPU_HANDOFF_2026-12-23_data
for f in $(cut -f1 videos_needed_all103.txt); do [ -s /path/to/lvbench_videos/$f ] || echo "missing $f"; done    # or videos_needed_jobs_A_D.txt
```

### 2.6 Question file and seed file
```bash
H=$SMT_ROOT/tasks/GPU_HANDOFF_2026-12-23_data
O=$SMT_ROOT/experiments/ovo_bench
mkdir -p $O/data
sed "s#__VIDEO_DIR__#/path/to/lvbench_videos#g" $H/lvb_full_stream.template.jsonl > $O/data/lvb_full_stream.jsonl
cp $H/r47_seed_index.json $O/r47_seed_index.json
cp $SMT_ROOT/tasks/T001_data/qsel51.json $O/data/qsel51.json          # Job 3 only: list of its 20-video subset
grep -c '"video": "/path/to/lvbench_videos/' $O/data/lvb_full_stream.jsonl   # must print 1549
```

### 2.7 Environment variables (in every shell that runs a job)
```bash
export SMT_ROOT=/path/to/streaming_memory_training
export MEMC_MODEL=/path/to/models/Qwen3.5-9B            # Jobs 1 and 2
export GEMMA_MODEL=/path/to/models/gemma-4-E4B-it       # Job 3
export PYTHONPATH=                                       # or the fallback path of §2.3
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/tmp/triton_$$                  # one per process if processes share a node
cd $SMT_ROOT/experiments/ovo_bench
```
With a scheduler (e.g. SLURM), put these lines and one command of §3–§5 in each job script, one GPU per job.

## 3. Job 1 — Qwen3.5-9B main comparison (`m161.py`, parts 11–31)

**Smoke** (one short video, 3 questions, ≈ 15 min):
```bash
mkdir -p results/r161/logs results/r161_smoke
python m161.py --smoke 3 --outdir results/r161_smoke/lvb > results/r161_smoke/smoke.out 2>&1; echo "exit $?"
```
Pass = exit 0 and a line starting `CHECK {` that contains `"pass": true`.

**Full run**, one process per part, P = 11, 12, …, 31 (21 parts, 2–4 videos each; ≈ 1.0 h per part on H100, 1.45 h on A100):
```bash
python m161.py --part P --nparts 32 > results/r161/logs/m161_P.out 2>&1
```
A part is done when the process exits 0 and its log ends with `ALL_DONE161`. The first video of each part prints a `CHECK` line; it
must contain `"pass": true` (otherwise the process exits 3).

**Outputs to return:** `results/r161/lvb/` (per video: `<video>.jsonl`, `<video>.other.jsonl`, `<video>.store.npz`), `results/r161/logs/`,
`results/r161_smoke/`. Do not return `results/r161/donor/` (temporary files, deleted automatically).

## 4. Job 2 — Qwen3.5-9B score weighting (`m173.py`, parts 19–39)

**Smoke** (≈ 25 min):
```bash
mkdir -p results/r173/logs results/r173_smoke
python m173.py --smoke 1 --outdir results/r173_smoke/lvb --mode seq > results/r173_smoke/smoke.out 2>&1; echo "exit $?"
```
Pass = exit 0 and a `CHECK {` line with `"pass": true`. The smoke also times a batched mode and prints `BATCH_OK`: ignore it, the full
run uses `--mode seq`.

**Full run**, P = 19, 20, …, 39 (21 parts; ≈ 0.65 h per part on H100):
```bash
python m173.py --part P --nparts 40 --mode seq > results/r173/logs/m173_P.out 2>&1
```
Done = exit 0 and the log ends with `ALL_DONE173`. `CHECK_FAILED173` with exit code 3 = a failed check: stop and report.

**Outputs to return:** `results/r173/lvb/`, `results/r173/logs/`, `results/r173_smoke/`.

## 5. Job 3 — Gemma 4 E4B two-pass read (`gemma3r.py`)

Each question is answered on two memories (ours and a random one), with a plain read and five variants of a second, re-weighted read.
`flash_attn`, `triton` and `flash-linear-attention` are not used by this job.

**Smoke** (2 videos, first 300 s, ≈ 10 min):
```bash
mkdir -p results/rg3/logs
python gemma3r.py --part 0 --nparts 10 --maxsec 300 --outdir results/rg3/smoke > results/rg3/logs/smoke.out 2>&1; echo "exit $?"
```
Pass = exit 0, a line `CHECK_READ {` with `"pass": true`, and `ALL_DONE_GEMMA3R` at the end. Accuracy printed by the smoke is meaningless.

**20-video subset** (≈ 2–3 GPU-h), P = 0 … 4, then its summary:
```bash
python gemma3r.py --part P --nparts 5 --outdir results/rg3/lvb20 > results/rg3/logs/sub_P.out 2>&1
python an_gemma3r.py results/rg3/lvb20 > results/rg3/logs/an_lvb20.out          # after all 5 parts: needs 20 .jsonl files
```
**Full set** (≈ 12–15 GPU-h), P = 0 … 25, then its summary (no need to wait for anyone after the subset):
```bash
python gemma3r.py --vset all --part P --nparts 26 --outdir results/rg3/lvb_full > results/rg3/logs/full_P.out 2>&1
python an_gemma3r.py results/rg3/lvb_full > results/rg3/logs/an_full.out        # after all 26 parts: needs 103 .jsonl files
```
Done = exit 0 and `ALL_DONE_GEMMA3R` at the end of the log. Exit code 3 = a failed check: stop and report. Exit code 4 (`NOT FINISHED`) =
some videos of that part have no result, usually out of memory: rerun that part on an 80 GB GPU.

**Outputs to return:** `results/rg3/` (smoke, lvb20, lvb_full, logs). Paste the tables printed in `an_lvb20.out` and `an_full.out` into the issue.

## 6. Check completeness, then return the results

**Completeness check** (run from `experiments/ovo_bench`; prints one line per job; every `missing` list must be empty):
```bash
python - <<'EOF'
import json, os
P = json.load(open(os.environ['SMT_ROOT'] + '/tasks/GPU_HANDOFF_2026-12-23_data/parts_and_videos.json'))
for job, key, folder, parts in (('1', 'A_ovo161', 'results/r161/lvb', range(11, 32)), ('2', 'D_ovo173', 'results/r173/lvb', range(19, 40))):
    vids = [v for p in parts for v in P[key][str(p)]]
    print('Job', job, len(vids), 'videos, missing:', [v for v in vids if not os.path.exists(f'{folder}/{v}.jsonl')])
vids = [l.split()[0][:-4] for l in open(os.environ['SMT_ROOT'] + '/tasks/GPU_HANDOFF_2026-12-23_data/videos_needed_all103.txt') if l.strip()]
print('Job 3', len(vids), 'videos, missing:', [v for v in vids if not os.path.exists(f'results/rg3/lvb_full/{v}.jsonl')])
EOF
```
Expected: Job 1 = 65 videos, Job 2 = 59, Job 3 = 103.

**Return through git.** Create the branch `handoff-results-2026-12-23` from `dev` (never merge it into `dev`) and copy outputs into
`handoff_results/job<N>/`, keeping the folder structure. Outputs are git-ignored, so add them with `-f`:
```bash
cd $SMT_ROOT && git checkout -b handoff-results-2026-12-23 origin/dev        # first time; later: git checkout handoff-results-2026-12-23
mkdir -p handoff_results/job1 && cp -r experiments/ovo_bench/results/r161 experiments/ovo_bench/results/r161_smoke handoff_results/job1/
rm -rf handoff_results/job1/r161/donor
git add -f handoff_results/job1 && git commit -m "handoff results: job 1 (<parts done>)" && git push origin handoff-results-2026-12-23
```
Job 2: `results/r173`, `results/r173_smoke` → `handoff_results/job2/`. Job 3: `results/rg3` → `handoff_results/job3/`.
Push after each smoke and each finished job; partial pushes during a long job are welcome. Sizes: Job 1 ≈ 20 MB, Job 2 ≈ 10 MB,
Job 3 < 20 MB. If you cannot push to this repository, attach a `.tar.gz` of the same folders to the issue or share a download link.

## 7. Reporting in the issue

Post a comment after each smoke, when each full run starts, and when it finishes (or fails):
```
Job <1|2|3> — <smoke | full run started | full run finished | failed>
GPU: <model, memory>; GPU-hours used so far: <n>
Parts done: <list>; failed or rerun: <list and why>
CHECK line(s): <paste the smoke's CHECK line; for full runs, confirm every part's CHECK line has "pass": true>
Completeness check (§6): <output line for this job>
Pushed: handoff-results-2026-12-23 @ <commit>
Problems: <none | description + the last 20 lines of the log>
```

## 8. Troubleshooting

| Symptom | What to do |
|---|---|
| `torch.OutOfMemoryError` / CUDA out of memory | Rerun the same part on an 80 GB GPU (outputs resume). Job 3 signals this with exit code 4. |
| Process killed (preemption, time limit, node failure) | Rerun the same command; finished videos are skipped. |
| Exit code 3, or a `CHECK` line without `"pass": true` | Stop that job and report (§7) with the log; do not rerun past it. |
| `FileNotFoundError` for a video | Check §2.5 and the path used in §2.6. |
| `FileNotFoundError` for `data/lvb_full_stream.jsonl`, `r47_seed_index.json` or `data/qsel51.json` | Redo §2.6. |
| `ImportError` for `fla` / `flash_attn` | Recheck §2.3; for `fla`, the repository fallback via `PYTHONPATH`. |
| A part finishes in seconds with `ALL_DONE…` | Its videos were already done (resume); check the outputs exist with §6. |
