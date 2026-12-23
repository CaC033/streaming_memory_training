# GPU handoff, 2026-12-23: top-priority jobs for the paper deadline

Owner: Bryan (with Claude). Spartan queues are too slow to finish these before the deadline, so these jobs go to a collaborator's
own cluster (no Spartan access needed: plain `python` commands, any scheduler). Each job is self-contained: same code, same seeds, same video split as on Spartan, so the results merge with the parts
already done there. Questions → Bryan.

| Job | What it gives the paper | Priority | Status | GPU-hours (est.) | Videos |
|---|---|---|---|---|---|
| **A** | 9B main table on LVBench (ovo-161): Later-Use Memory vs Random / Recent / DeltaS, other-video control, question only | **Must** | ready (smoke-tested on Spartan) | ~22 H100-h / ~30 A100-h | 69 |
| **B** | Cost of scoring per chunk, time and peak memory (T006 / ovo-164) | **Must** | script written, **smoke not run yet** | ~2–4 | 5 |
| **C** | 9B check: scoring on arrival vs the current score (T005 reshaped / ovo-163), because they tie on 2B (ovo-162) | High | **waits for Bryan + Yue's go and a code review**; do not start | ~30 | 103 |
| **D** | Salience-weighted votes on 9B, remaining parts (T018 / ovo-173) | High | ready (smoke-tested on Spartan) | ~15 H100-h / ~25 A100-h | 59 |

Run in the order A → B → D; C only after a written go from Bryan. Jobs A and D can share GPUs: every part is an independent process.

## 1. Setup (once)

**GPU.** One GPU per process; 40 GB is enough (peak allocated 21.4 GB for 9B), 80 GB A100/H100 preferred. L40S also worked.
Mixed GPU types are fine for A, C and D (each video's streams run in one process, so comparisons stay paired). Job B must run
alone on one GPU type (timing).

**Environment** (the versions used on Spartan; keep them):
```
python 3.10
torch==2.10.0+cu128  torchvision==0.25.0+cu128  triton==3.6.0
transformers==5.5.4  accelerate==1.13.0  safetensors==0.7.0
flash_attn==2.8.3  flash-linear-attention==0.5.2  fla-core==0.5.2
decord==0.6.0  av==13.1.0  numpy==1.26.3  einops==0.8.0  qwen-vl-utils==0.0.14
```
(If `flash-linear-attention` cannot be installed, the repo carries a copy: set `PYTHONPATH=$SMT_ROOT/experiments/lvu_oracle_ecbench/pylib`.)

**Code.** `git clone https://github.com/RenaGao/streaming_memory_training.git && git checkout dev` (commit noted in §5 of the reply
to Bryan). Do not edit any script; if one fails, send the log.

**Models.** `Qwen/Qwen3.5-9B` from Hugging Face (about 19 GB) for all jobs; `Qwen/Qwen3.5-2B` in addition for job B. Both are
loaded with `attn_implementation='flash_attention_2'`; the script picks the model from `MEMC_MODEL`.

**Data** (bundle `gpu_handoff_2026-12-23.tar.gz`, about 1 MB, from Bryan; videos sent separately or downloaded from LVBench):
- `lvb_full_stream.template.jsonl` → replace `__VIDEO_DIR__` with your LVBench video folder and save as
  `$SMT_ROOT/experiments/ovo_bench/data/lvb_full_stream.jsonl`:
  `sed "s#__VIDEO_DIR__#/path/to/lvbench_videos#g" lvb_full_stream.template.jsonl > $SMT_ROOT/experiments/ovo_bench/data/lvb_full_stream.jsonl`
- `r47_seed_index.json` → `$SMT_ROOT/experiments/ovo_bench/r47_seed_index.json`
- Videos: `videos_needed_jobs_A_D.txt` (85 videos, 47 GB, for A and D); `videos_needed_all103.txt` (all 103, 58 GB, needed for C).
  File names are `<youtube id>.mp4`, as in LVBench.
- `parts_and_videos.json`: which videos each part processes (for checking only; the scripts compute it themselves).

**Environment variables** (every run):
```
export SMT_ROOT=/path/to/streaming_memory_training
export MEMC_MODEL=/path/to/Qwen3.5-9B
export PYTHONPATH=            # empty when flash-linear-attention is installed in the env
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=/tmp/triton_$$
cd $SMT_ROOT/experiments/ovo_bench
```

**Rules for all jobs.**
- Run the smoke first; start the full job only if the smoke's checks pass (exit code 0). Send the smoke log either way.
- Each script writes one output file per video (`.tmp`, then renamed) and **resumes**: if a process dies, rerun the same command.
- Keep each process's stdout/stderr: `python ... > logs/<job>_<part>.out 2>&1`.
- Exit code 3 means a built-in check failed: stop that job and send the log.

## 2. Job A — ovo-161, parts 10–31 (Must)

Smoke (shortest video, 3 questions, about 20 min):
```
python m161k.py --smoke 3 --outdir results/r161k_smoke/lvb
```
Pass = a line `CHECK {... "pass": true, "snap_eq": {"base": "all", ...}}`, a line `CHECK_SNAPONLY {"ok": true, ...}`, exit code 0.

Full run, one process per part, any order, in parallel:
```
for P in $(seq 10 31); do python m161k.py --part $P --nparts 32 > results/r161/logs/m161k_${P}.out 2>&1; done   # or one GPU per P
```
`mkdir -p results/r161/logs` first. Each part takes about 1.0 h on H100, 1.45 h on A100.
Disk: snapshots of the memory at the end of each video, about 1.2 GB per video (~85 GB for the 69 videos) in `results/r161/snap/`.
Send back: `results/r161/lvb/` (all `.jsonl`, `.other.jsonl`, `.store.npz`), `results/r161/snap/*/done.json`, the logs;
the snapshot `.pt` files only if Bryan asks (large). Do not send `results/r161/donor/` (temporary).

## 3. Job B — ovo-164, cost of scoring (Must)

```
MEMC_MODEL=/path/to/Qwen3.5-2B python m164.py --smoke 1 --outdir results/r164_smoke/2B     # check: exit code 0, send log
MEMC_MODEL=/path/to/Qwen3.5-2B python m164.py --outdir results/r164/2B                       # 5 videos
MEMC_MODEL=/path/to/Qwen3.5-9B python m164.py --smoke 1 --outdir results/r164_smoke/9B
MEMC_MODEL=/path/to/Qwen3.5-9B python m164.py --outdir results/r164/9B
```
Run all four on **the same GPU type, nothing else on that GPU** (timings). Note the GPU model. Send back `results/r164/` and the logs.
(Claude checks m164.py once more before you start; wait for Bryan's go on this job.)

## 4. Job C — ovo-163, 9B arrival check (High; do not start without a written go)

Streams in one process per video: current score (`base`), score on arrival only (`arrival`), 1-s window (`w1`); full LVBench, 32 parts.
```
python m163.py --smoke 3 --vars base,arrival,w1 --outdir results/r163_smoke/lvb
for P in $(seq 0 31); do python m163.py --part $P --nparts 32 --vars base,arrival,w1 > results/r163/logs/m163_${P}.out 2>&1; done
```
Needs all 103 videos. Send back `results/r163/lvb/` and the logs.

## 5. Job D — ovo-173, parts 19–39 (High)

```
python m173.py --smoke 1 --outdir results/r173_smoke/lvb --mode seq      # pass: CHECK {... "pass": true ...}, exit 0
for P in $(seq 19 39); do python m173.py --part $P --nparts 40 --mode seq > results/r173/logs/m173_${P}.out 2>&1; done
```
`mkdir -p results/r173/logs` first. About 0.65 h per part on H100. Send back `results/r173/lvb/` and the logs.

## 6. Coordination with Spartan (Bryan's side)

The same parts are still queued on Spartan (A: job 37038612 parts 10–31; D: job 36922908 parts 19–39). When you confirm a job has
started, Bryan cancels those parts on Spartan so nothing runs twice. Results come back to Bryan, who merges them into the Spartan
folders; Claude checks every file (checks in the video rows, counts per part) before any analysis.
