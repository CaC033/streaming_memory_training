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

## 2. Setup (once)
**GPU.** One GPU per process, 40 GB or more. Mixed GPU types are fine.

**Packages** (the versions the code was written for):
```
python 3.10
torch==2.10.0  torchvision==0.25.0  transformers==5.5.4  accelerate==1.13.0  safetensors==0.7.0
decord==0.6.0  av==13.1.0  numpy==1.26.3  pillow==10.2.0
```
**Model and videos.** `google/gemma-4-E4B-it` from Hugging Face, and the 103 LVBench videos in one folder, named `<youtube id>.mp4`.

**Code and question files.** The question files are in the repo; `restore_lvb.py` only fills in your video folder.
```bash
export GEMMA_MODEL=/path/to/gemma-4-E4B-it
export SMT_VIDEO_DIR=/path/to/lvbench_videos
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

git clone https://github.com/RenaGao/streaming_memory_training.git && cd streaming_memory_training && git checkout dev
mkdir -p experiments/ovo_bench/data experiments/ovo_bench/results/rg3/logs
python tasks/T001_data/restore_lvb.py tasks/T001_data/lvb_full_stream.jsonl experiments/ovo_bench/data/lvb_full_stream.jsonl $SMT_VIDEO_DIR
cp tasks/T001_data/qsel51.json experiments/ovo_bench/data/
cd experiments/ovo_bench
```

## 3. Run
**Step 1 — smoke, about 10 min.** Two videos, first 300 s.
```bash
python gemma3r.py --part 0 --nparts 10 --maxsec 300 --outdir results/rg3/smoke > results/rg3/logs/smoke.out 2>&1; echo "exit code $?"
```
Go on only if the exit code is 0 and the log has `CHECK_READ {... "pass": true}` and `ALL_DONE_GEMMA3R`. Accuracy from this step means nothing.

**Step 2 — 20-video subset, about 2-3 GPU-hours.** Shows the direction; decides nothing.
```bash
for P in $(seq 0 4); do python gemma3r.py --part $P --nparts 5 --outdir results/rg3/lvb20 > results/rg3/logs/sub_$P.out 2>&1; done
python an_gemma3r.py results/rg3/lvb20 | tee results/rg3/an_lvb20.out          # when 20 .jsonl files are there
```
**Step 3 — full LVBench, about 12-15 GPU-hours.** All 103 videos.
```bash
for P in $(seq 0 25); do python gemma3r.py --vset all --part $P --nparts 26 --outdir results/rg3/lvb_full > results/rg3/logs/full_$P.out 2>&1; done
python an_gemma3r.py results/rg3/lvb_full | tee results/rg3/an_full.out        # when 103 .jsonl files are there
```
The parts are independent: with several GPUs, run one `P` per GPU instead of the loop.

**If something stops**
- Killed or crashed: run the same command again. Finished videos are skipped. Use one output folder per setting.
- Exit code 3, `NOT FINISHED`: some videos of this part have no result, usually out of memory (`<video>.oom` in the output folder). Run the part again on an 80 GB GPU.
- Exit code 1, `CHECK FAILED`: a built-in check failed. Do not change the check; send the log.

## 4. Send back
To Yue: the folders `results/rg3/lvb20` and `results/rg3/lvb_full` (`.jsonl` files), the two `an_*.out` files and `results/rg3/logs`.
Yue's side writes the report and the ledger row.

## 5. How the result is read (written before any run)
`an_gemma3r.py` prints accuracy per store and read, each read minus plain with a video-level 95% CI, and the gain on our store minus the gain on
the random store. Full set only, `raw - plain`, mean of the 4 option orders:

| Outcome | Meaning | Next |
|---|---|---|
| gain on our store (CI above 0), and larger than on the random store (CI above 0) | transfers, and suits our memory | discuss as an add-on; confirm on Video-MME |
| gain on either store, difference between them includes 0 | transfers, as a read any baseline can use | at most a side note; every baseline gets it too |
| no CI above 0 | no measurable gain on Gemma | do not call the read cross-model |

`other` should be at or below plain. The rules use `raw` because the projection added nothing on Qwen3.5-9B.

## 6. Notes
- Only `gemma3r.py`, `an_gemma3r.py` and the two question files are needed. `gemma3r.py` is built by `mk_gemma3r.py` from `gemma2b.py` + `gemma3r_new.py`.
- The PR's depth rule picks layers 17 and 23 on Gemma. Layers 29 / 35 / 41 reuse layer 23's keys and values, so they get layer 23's bias. Hiding
  layer 23's store cost nothing in ovo-176, so layer 23 may be a weak pointer.
- Review: `experiments/ovo_bench/reviews/gemma3r_review.md`.
