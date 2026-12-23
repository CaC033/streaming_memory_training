# T019 — Does the PR #14 two-pass read also work on Gemma 4? (code ready, needs a runner)

Status: **Incomplete** (code ready; waiting for someone to run it) · Priority: **Medium** · Category: **LC6 question-time read** · Owner: open
Asked for by Yue, 2026-12-23. Evaluation only, no training. PR: [#14](https://github.com/RenaGao/streaming_memory_training/pull/14).

## 0. Claim, why, expected result, outcomes (written before any run)
**Claim.** The read of PR #14 (`bayes_kl_gated`: the question's own mid-depth attention becomes a log-prior bias on the stored entries in a
second read) is described as model-agnostic, but it has only been run on Qwen3.5. If it is general, it should raise accuracy on Gemma 4 E4B
with the same constants, nothing tuned.
**Control.** The same read on a Random store of the same size, in the same job. A read that helps every store equally is a trick any baseline
can copy, not part of the Later-Use Memory contribution. (On Qwen3.5-9B this control is ovo-177, still finishing.)
**Expected.** About +1 to +2 points if it transfers. Not certain: the rule picks layers 17 and 23 on Gemma, and hiding layer 23's store
cost nothing in ovo-176, so layer 23 may be a weak pointer.

| Outcome (full set, `raw - plain`, mean of 4 option orders) | Meaning | Action |
|---|---|---|
| CI above 0 on our store, and gain(ours) - gain(rand) CI above 0 | transfers, and helps our store more | discuss as an add-on; confirm on Video-MME |
| CI above 0 on either store, difference includes 0 | transfers, as a generic read | at most a side note; every baseline must get it too |
| CIs include 0 | no measurable gain on Gemma | do not call the read cross-model |

## 1. What runs
Gemma 4 E4B, LVBench, 1 frame per second, question at the video end, 4 cyclic option orders, M = 8,192 (same as ovo-176). Two streams per
video in one job: `ours` (Later-Use store) and `rand` (Random store). Reads on each store, on the same cache:

| Read | What it does |
|---|---|
| plain | normal read |
| `raw` | second read, biased by the question's own attention |
| `raw_nogate` | `raw` without the KL gate: does the gate matter? |
| `sub` | attention with the template-token part projected out first |
| `sub_ts` | `sub` + timestamp rule = PR #14 as shipped |
| `other` | bias taken from another question of the same video (control: must not help) |

Layers 29 / 35 / 41 reuse layer 23's keys and values, so they get layer 23's bias.
Files in `experiments/ovo_bench/`: `gemma3r.py` (built by `mk_gemma3r.py` from `gemma2b.py` + `gemma3r_new.py`), `gemma3r.slurm`,
`an_gemma3r.py`, `reviews/gemma3r_review.md`.

## 2. Before you start
- Branch `dev`, `git pull --rebase`. Take the next free experiment id, add your row to `experiments/RUNNING.md`, commit and push **before** submitting.
- One GPU with at least 40 GB per job (ovo-176 peaked at 23.3 GB with five streams; long videos are the reason for the margin).
- Python with `torch`, `transformers` 5.5.4, `decord`, `numpy`. On Spartan punim2888 the defaults in the job file already point to it.
- Data under `experiments/ovo_bench/data/` (not in git): `lvb_full_stream.jsonl` (1,549 questions) and `qsel51.json` (the 20-video subset). On
  Spartan punim2888 both are in place. Elsewhere copy them from there, or ask Yue.

Only if you run outside punim2888:
```bash
export SMT_ROOT=/path/to/this/repo
export GEMMA_MODEL=/path/to/gemma-4-E4B-it          # google/gemma-4-E4B-it on Hugging Face
export SMT_PY=/path/to/python
export SMT_VIDEO_DIR=/path/to/lvbench/videos      # files named <youtube id>.mp4
# and add to every sbatch:  -A <project> -p <partitions> --qos=<qos> --exclude= -o $SMT_ROOT/experiments/ovo_bench/results/rg3/logs/%x_%A_%a.out
```

## 3. Steps
```bash
cd ${SMT_ROOT:-/data/gpfs/projects/punim2888/InteractionMEM-TTT}/experiments/ovo_bench
PY=${SMT_PY:-/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python}
mkdir -p results/rg3/logs          # SLURM needs the log folder to exist
```
**Step 1 — smoke (about 10 min).** Two videos, first 300 s. Use one output folder per setting; finished videos are never recomputed.
```bash
export ARGS="--part 0 --nparts 10 --maxsec 300 --outdir results/rg3/smoke"
sbatch --time=00:30:00 --export=ALL -J gm3s gemma3r.slurm
```
Go on only if the log has `CHECK_READ` with `"pass": true` at its end, `ALL_DONE_GEMMA3R`, and `rc=0`. Accuracy from this step means nothing.

**Step 2 — 20-video subset (about 2-3 GPU-h).** Shows the direction and the evidence table; decides nothing.
```bash
export ARGS="--part \$SLURM_ARRAY_TASK_ID --nparts 5 --outdir results/rg3/lvb20"
sbatch --array=0-4 --export=ALL -J gm3 gemma3r.slurm
$PY an_gemma3r.py results/rg3/lvb20 | tee results/rg3/an_lvb20.out          # when 20 .jsonl files are there
```
**Step 3 — full LVBench (about 12-15 GPU-h).** All 103 videos; the 20 are run again so that everything is paired. Post the subset table on the PR before starting.
```bash
export ARGS="--vset all --part \$SLURM_ARRAY_TASK_ID --nparts 26 --outdir results/rg3/lvb_full"
sbatch --array=0-25 --export=ALL -J gm3f gemma3r.slurm
$PY an_gemma3r.py results/rg3/lvb_full | tee results/rg3/an_full.out        # when 103 .jsonl files are there
```
On Spartan, after every `sbatch`: `scontrol update JobId=<id> QOS=publicgpu`.

**No SLURM?** The job file only sets the environment and calls `gemma3r.py`; every part is an independent process on one GPU (package versions as in
[GPU_HANDOFF_2026-12-23.md](GPU_HANDOFF_2026-12-23.md) section 1). With the variables of section 2 exported:
```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$PY gemma3r.py --part 0 --nparts 10 --maxsec 300 --outdir results/rg3/smoke > results/rg3/logs/smoke.out 2>&1; echo "exit code $?"
for P in $(seq 0 4);  do $PY gemma3r.py --part $P --nparts 5 --outdir results/rg3/lvb20 > results/rg3/logs/sub_$P.out 2>&1; done                 # step 2
for P in $(seq 0 25); do $PY gemma3r.py --vset all --part $P --nparts 26 --outdir results/rg3/lvb_full > results/rg3/logs/full_$P.out 2>&1; done   # step 3
```
Send back the output folders (`.jsonl` files) and the logs.

**If something stops**
- Preempted or timed out: submit the same array index with the same `ARGS`. Finished videos are skipped.
- `NOT FINISHED`, exit code 3: some videos of this part have no result (usually out of memory). Resubmit the part.
- `CHECK FAILED`, exit code 1: do not loosen the check and do not resubmit. Post the `CHECK` and `CHECK_READ` lines on the PR.
- `<video>.oom` in the output folder: resubmit that part on a GPU with 80 GB (`-p gpu-a100,gpu-h100`).
- Commas in `ARGS` only survive through `export` + `--export=ALL` as above, not through `--export=ALL,ARGS=...`.

## 4. Reading the output
`an_gemma3r.py` prints: accuracy per store and read; each read minus plain with a video-level 95% CI and flips; gain on our store minus gain
on Random; three rules (G0 works on ours, G1 works on Random, G2 more on ours); and how strongly each judge layer's attention points at the
annotated evidence seconds (1 = chance; Qwen3.5-9B: about 4 at layer 11 and 5 at layer 15). The rules use `raw`, because the projection added
nothing on Qwen3.5-9B; PR #14 as shipped is the `sub_ts` row. `other` should be at or below plain.

## 5. When done
Report (`reports/NN_date_gemma_two_pass_read.md`, 4 KB at most), ledger row, RUNNING.md row to done, this ticket to `Done (<id>)`, as in AGENTS.md section 4.
Post the printed tables on PR #14.
