# T001 — Full LVBench, four Qwen3.5 sizes: keep-everything (full KV) vs B1-like bounded store

Status: **ready / awaiting budget approval** — do not submit any job until the user approves the GPU budget (§6.2). Not claimed.
Written 2026-11-13; user decisions of 2026-11-13 are in §10. Evaluation only — **no training of any kind, and LVBench must never enter any
training data** (user rule).
Read first: [`docs/HANDOFF.md`](../docs/HANDOFF.md) (variables `PROJECT_ROOT`, `MODELS_DIR`, environment, hard-coded paths,
Spartan appendix) and [`AGENTS.md`](../AGENTS.md) (records, claiming an id, smoke rules). All paths below are relative to
`experiments/ovo_bench/` unless they start with `experiments/`, `docs/`, `tasks/` or `$`. Every number here is copied from the
file named next to it; numbers marked **estimate** are extrapolations, not measurements.

## 0. Prior check (AGENTS.md §4.1)

- ovo-100 (`reports/100_2026-11-09_segment_path_on_2b.md`): Qwen3.5-2B, LVBench 20 videos / 314 q: full KV 139, per-head 144,
  B1-like 162, question only 87; full KV − B1-like −23 [−43, −4].
- ovo-102 (`reports/102_2026-11-10_bounded_vs_full_on_0p8b.md`, table `results/r102/an102_out.md`): 0.8B full KV 159, B1-like
  155, +4 [−9, +17], Spearman ρ = −0.06 (p = 0.788); the 9B row there (208 / 181, +27 [+18, +35]) comes from
  `results/r65/an65_perq.csv`, i.e. an older bounded read (ovo-51 store), not this B1 script.
- ovo-103 (`reports/103_2026-11-10_why_2b_full_kv_worse.md`): 2B first-3-layers-keep-all 117, full KV 137, B1-like 160 in one job;
  0.8B 156 / 157 / 153.
- 9B on full LVBench (1,549 q) so far comes from **two different scripts and jobs**: full KV 59.3% (ovo-03 / ovo-18 / ovo-54,
  `experiments/SYNTHESIS.md` §0.2; per-question files `results/lvb_main/full_use_b0_M8192_p*.jsonl` + `results/lvb_topup/`,
  script `ovo_stream4.py`) and B1 (old store in layers 3/7/11/15) 874 / 1,549 = 56.4% (ovo-70, `SYNTHESIS.md` §2.3, `m70.py`).
  This task replaces both with one script, one job per video.
- No experiment has run 4B yet; 0.8B and 2B have only the 20-video subset.

## 1. Goal and question

Fill in the size axis on the **full LVBench (103 videos, 1,549 questions)**: Qwen3.5-0.8B, 2B, 4B, 9B, each with two reads of the
same video in the same job:

1. **full KV** ("keep everything"): all tokens kept, block prefill;
2. **B1-like bounded store**: long-term detail entries only in the first half of the full-attention layers (budget moved there),
   the other full-attention layers keep only prompt prefix + recent window; same total entries as 8,192 per layer.

**The question the user wants answered: is "keeping everything (full KV) does worse" something that happens only on 2B?**
Equivalently: across 0.8B / 2B / 4B / 9B, is full KV − B1-like negative only for 2B, and how does it depend on video length?
On the 20-video subset the sign flips with size (0.8B +4, 2B −23, old 9B +27; ovo-102 table 2).

The only evaluation set is LVBench (all 1,549 questions). long_train is **not** part of this task (user decision).

## 2. Models

| size | local copy on Spartan (`$MODELS_DIR`) | HF repo | layers | full-attention layers | query heads | KV heads × head_dim | hidden |
|---|---|---|---|---|---|---|---|
| 0.8B | `Qwen3.5-0.8B` (1.7 GiB) | `Qwen/Qwen3.5-0.8B` | 24 | 3/7/11/15/19/23 (6) | 8 | 2 × 256 | 1024 |
| 2B | `Qwen3.5-2B` (4.3 GiB) | `Qwen/Qwen3.5-2B` | 24 | 3/7/11/15/19/23 (6) | 8 | 2 × 256 | 2048 |
| 4B | **not on Spartan** | `Qwen/Qwen3.5-4B` (2 safetensors shards, 9,332,636,078 bytes on the hub) | 32 | 3/7/11/15/19/23/27/31 (8) | 16 | 4 × 256 | 2560 |
| 9B | `Qwen3.5-9B` (19 GiB) | `Qwen/Qwen3.5-9B` | 32 | 3/7/11/15/19/23/27/31 (8) | 16 | 4 × 256 | 4096 |

Sources: local `config.json` files; for 4B the hub `config.json` (fetched 2026-11-13; also: Gated DeltaNet 16 key heads / 32 value
heads × 128, conv kernel 4, tied embeddings, vision tower depth 24 → 2560, same rope as the others: theta 1e7, partial 0.25,
mrope [11, 11, 10]). After downloading 4B, re-read these fields from the local `config.json` and stop if they differ.

Download 4B (login node on Spartan has internet):
```bash
HF_HOME=$HF_HOME python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3.5-4B', local_dir='$MODELS_DIR/Qwen3.5-4B')"
```

**Layer rule (user decision, 2026-11-13): for every size, the B1-like store keeps detail entries in the first half of the
full-attention layers** — 0.8B and 2B: layers 3/7/11 (prefix + recent window only in 15/19/23); 4B and 9B: layers 3/7/11/15
(prefix + window only in 19/23/27/31). This is exactly what `m100a.py` already does; no code change. Details: the scripts take the model's full-attention layers from its
config (`FULL`, `memc3`/`memc.py`) and set B1 as "first half store with factor 2, second half factor 0":
`CONF['b1'] = [2] * (NL // 2) + [0] * (NL - NL // 2)` (`m100a.py`). `M100_FAC` is **not** read by `m100a.py` (it passes `facl=`
explicitly; `M100_FAC` only changes the default of `m100lib.stream100`). So with no code change:
- 0.8B / 2B (6 full layers): store in 3/7/11, prefix + window in 15/19/23 (as ovo-100/102);
- 4B / 9B (8 full layers): store in 3/7/11/15, prefix + window in 19/23/27/31. For 9B this is exactly the established B1
  (ovo-70, SYNTHESIS §2.3).
(Keeping only 3 store layers on an 8-layer model was considered and not chosen: at equal bytes it would need a non-integer factor
8/3 and a code change.)

## 3. Fixed settings (copied from the code and reports; do not change)

- Frozen model, bf16, `attn_implementation='flash_attention_2'` for encoding (`memc.py:12`); answer pass through the SDPA patch
  of `m78lib`/`m90lib` (ovo-103: "编码 flash_attention_2 bf16，答题 SDPA bf16").
- Chat template with `enable_thinking=False` (`m38lib.py:41`). Stream prompt text: "The following is a video stream, shown in
  time order." (`m38lib.TXT0`); prompt prefix P = 14 tokens on 0.8B/2B (`results/r102/s1lvb/*.jsonl` video rows, `lay[].P`).
- 2 fps, 1-s chunks, 2 frames per chunk, chunk timestamps k + 0.25 s, frames decoded with decord at (k + 0.0, k + 0.5) s
  (`m38lib.Vid`); frame size from `dims(w, h)` = 98–112 visual tokens per chunk at the video's aspect ratio (32-px patches);
  about 122.0 tokens per second of video on average (`results/r100/s1lvb`, full_tokens / nC).
- Video length per video `nC` = `nvis(max realtime of its questions)` (align "end"); all questions of a video are asked at the
  stream end position (`maxpos(S, nC − 1)`).
- Budget: 8,192 entries per full-attention layer including the prompt prefix and the recent window (`m90lib.MBUD = 8192`,
  `WN = 1024`; per-chunk schedule `min(8192, tokens so far)`); the recent window holds whole 1-s chunks, 984 entries at the end
  on the subset. Retention score = per (layer, KV head) later-use attention (`m100lib.stream100`). Seed per video from
  `r47_seed_index.json` (covers all 103 videos).
- Full KV: `m90lib.full_encode(S, VCc, block=48)` (block prefill of 48 chunks).
- Answer: LVBench suffix "\n" + question + "\nA. …\nD. …" + "\nAnswer with the option's letter from the given choices
  directly." + assistant start (`m38lib.suffix`); score per letter = logsumexp of the logits of the "X" and " X" tokens
  (`m38lib.lscore`); prediction = argmax over A–D.

## 4. Data

- Questions: `data/lvb_full_stream.jsonl` — 1,549 rows, 103 videos; fields `id, task, video (absolute path), video_rel, realtime,
  options, gt, ev_a, ev_b, …`. Task types (field `task`): entity recognition 560, event understanding 526, key information
  retrieval 196, reasoning 147, temporal grounding 65, summarization 55. Stream lengths: 1,809–8,396 s, median 3,664 s, total
  415,913 s; 47 videos (267,312 s, 64% of all seconds) are longer than 4,000 s; the longest is `QWXlvx1GoTY` (8,396 s).
- 20-video subset: `data/qsel51.json` (`videos` = 20 ids; their 314 questions; 53,622 s). The other 83 videos have 1,235
  questions and 362,291 s.
- Videos: `experiments/lvu_oracle_ecbench/data/videos_raw/<video_rel>.mp4`, all 103 present, 61.97 GB (10^9 B). Source: HF
  `AIWinter/LVBench` zip parts via `experiments/lvu_oracle_ecbench/prep_videos.py` (metadata HF `lmms-lab/LVBench`).
- Not needed: WeMM vectors, any `results/r1xx/tiles`.
- To copy to another machine: the 103 videos (61.97 GB) + `data/lvb_full_stream.jsonl` (860 KB; rewrite the absolute `video`
  paths, HANDOFF §e.2) + `data/qsel51.json` + `r47_seed_index.json` (in git) + the models (0.8B 1.7 GiB, 2B 4.3 GiB, 4B
  9.3 GB, 9B 19 GiB). Reused subset results (§7): `results/r100/s1lvb/` and `results/r102/s1lvb/` (20 small jsonl each).

**Step 0 — decoding check** (CPU, before any GPU job): every video opens with decord and the last needed frame decodes.
```bash
cd $PROJECT_ROOT/experiments/ovo_bench
python - <<'PY'
import json, math, collections
from decord import VideoReader, cpu
Q = [json.loads(l) for l in open('data/lvb_full_stream.jsonl')]; V = collections.defaultdict(list)
for q in Q: V[q['video_rel']].append(q)
bad = []
for v, qs in V.items():
    try:
        vr = VideoReader(qs[0]['video'], ctx=cpu(0)); nC = max(max(1, int(math.floor(float(q['realtime']) + 0.5 + 1e-6))) for q in qs)
        i = min(len(vr) - 1, int(round((nC - 1 + 0.5) * vr.get_avg_fps()))); vr[i].asnumpy()
    except Exception as e: bad.append((v, repr(e)))
print('videos', len(V), 'bad', bad)
PY
```
Expect `videos 103 bad []`. Some videos need `DECORD_EOF_RETRY_MAX=40960` (`docs/pitfalls.md`).

## 5. Code to run

The archived `m100a.py` (ovo-100/102) runs four reads and has **no video-list argument** (it reads the 20 ids from
`data/qsel51.json`). Per AGENTS.md (never edit an archived script a report cites), create a **copy under a new name** (e.g.
`m112a.py`, use your claimed id) with only these changes:
1. `--vlist <json>`: a JSON list of video ids (default: `data/qsel51.json` `videos`); the same length-balanced split as now
   (`need` = stream length, greedy assignment over `--nparts`, `--part i`).
2. `--confs` (default `full:b1`): which reads to run; keep the code path of each read byte-identical to `m100a.py`
   (`full` = `full_encode`; `b1` = `stream100(..., facl=[2]*(NL//2)+[0]*(NL-NL//2))`). Do not run `perhead` or `qonly`.
3. Same output format as `m100a.py` (one file per video, written via `.tmp` + `os.replace`, skipped if it exists):
   `<outdir>/<video>.jsonl` = one row per question `{"kind": "q", "id", "video", "task", "gt", "nC", "lg": {"full": [4 letter
   scores], "b1": [...]}}` + one row `{"kind": "video", "video", "nC", "full_tokens", "sec": {"vision", "full", "b1"}, "info":
   {"b1": {"lay", "budget", "entries"}}, "gb_peak", "gpu", "smoke"}`.
4. Write `model`, `FULL`, `CONF` and the md5 of the script into the video row (extra key), so reuse can be checked later.

The copy needs an independent code review against `m100a.py` before GPU (AGENTS.md §4.4).

Video lists: write `data/t001_rest83.json` (the 83 ids not in `qsel51.json`) and `data/t001_all103.json` (all 103, sorted).

## 6. How to run (environment-independent)

```bash
cd $PROJECT_ROOT/experiments/ovo_bench
export PYTHONPATH=$PROJECT_ROOT/experiments/lvu_oracle_ecbench/pylib TRITON_CACHE_DIR=/tmp/triton_$USER \
       HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DECORD_EOF_RETRY_MAX=40960
# one command per (size, part); all reads of a video run inside the same process
MEMC_MODEL=$MODELS_DIR/Qwen3.5-4B python m112a.py --vlist data/t001_all103.json --confs full:b1 \
    --outdir results/rNNN/Qwen3.5-4B --part 0 --nparts 12
# 0.8B / 2B: --vlist data/t001_rest83.json (if §7 allows reuse), else data/t001_all103.json
# two-GPU videos (§6.3): same command with MEMC_DEVMAP=balanced and two visible GPUs, on their own video list
MEMC_DEVMAP=balanced CUDA_VISIBLE_DEVICES=0,1 MEMC_MODEL=$MODELS_DIR/Qwen3.5-9B python m112a.py --vlist data/t001_9b_2gpu.json \
    --confs full:b1 --outdir results/rNNN/Qwen3.5-9B --part 0 --nparts 8
```
Splitting: by video only (`--part/--nparts`); never split the two reads of one video across jobs — separate runs of the same read
differ: 2B reruns changed 7 (full) and 10 (B1) of 314 answers, right counts differed by 2 each; 0.8B 7 and 6 (ovo-103 table 4
notes). Merging: glob `<outdir>/*.jsonl` (and the reused 20-video directories), keep rows with `kind == "q"`, use only
`lg.full` / `lg.b1`; check 1,549 unique ids per size.

### 6.1 Smoke checks (one short job each, outputs under a path containing `smoke`)

1. **Identity**: on the shortest subset video (`--smoke 3` picks it), run archived `m100a.py --smoke 3` and the new copy in the
   **same job** on 2B; `lg.full` and `lg.b1` must be bitwise equal. This also decides reuse (§7).
2. **Budget**: `info.b1.budget.over_base_max == 0`; entries per layer at the stream end: 6-layer models
   `[15386, 15386, 15386, 998, 998, 998]` = 6 × 8,192 (ovo-100 report, `results/r102/s1lvb` video rows); for 8-layer models
   expect 4 × 15,386 + 4 × 998 = 8 × 8,192 if P = 14 and the window is 984 (check P on 4B/9B).
3. **Memory**: 4B on the longest video `QWXlvx1GoTY` (8,396 s), full + B1, on **one** 80 GB GPU; record `gb_peak`. This
   decides 4B single vs two GPUs (§6.3).
4. **Two-GPU identity**: on the shortest subset video, run the new copy once on one GPU and once with `MEMC_DEVMAP=balanced` on two
   GPUs (9B, and 4B if it needs two GPUs), in the same job; `lg.full` and `lg.b1` must agree (bitwise expected; if not bitwise,
   report the max letter-score difference and the number of changed answers before going on). The B1 path (`stream100`) has
   **never been run with `MEMC_DEVMAP=balanced`**: the only earlier two-GPU runs were full KV with `ovo_stream6b.py`
   (`full2gpu.slurm`, 9B, including the 8,396-s video into `results/lvb_topup/full_use_b0_M8192_qwx.jsonl`). `stream100` builds
   index tensors on `DEV = 'cuda'` (= cuda:0) and gathers the cache of every full-attention layer with them; if a layer's cache
   sits on cuda:1 this can fail with a device-mismatch error. If it fails, the copy may move each index to the device of that
   layer's cache (`Lr.keys.device`) — a code change that needs review and must pass check 4 and check 1 again.

### 6.3 Two GPUs for videos whose full KV does not fit (user decision)

- How: `MEMC_DEVMAP=balanced` (read in `experiments/memory_splice/memc.py:11`, passed as `device_map=` to
  `AutoModelForImageTextToText.from_pretrained`, so accelerate splits the layers over all visible GPUs), with exactly two visible
  GPUs (`CUDA_VISIBLE_DEVICES=0,1`, or `--gres=gpu:2` on SLURM). Both reads of the video stay in that one job.
- Record memory on both devices: `torch.cuda.max_memory_allocated()` without an argument reports cuda:0 only; the copy should
  write `gb_peak` per device (a recording-only change).
- "Does not fit" rule (applies to full KV, the larger of the two reads): a video goes to two GPUs if a single 80 GB GPU (A100 80 GB
  or H100) runs out of memory (CUDA out of memory) on it, or if its single-GPU `gb_peak` (allocated) is above 72 GB (90% of
  80 GB; allocated memory under-counts the allocator's reserved memory, hence the margin). Applied as:
  - **9B**: all 47 videos longer than 4,000 s go to two GPUs from the start (`docs/spartan.md`: 9B full KV on videos > about
    4,000–4,400 s ran out of memory on 80 GB); the 56 shorter videos run on one 80 GB GPU; any of them that runs out of memory is
    rerun on two GPUs (finished videos are skipped).
  - **4B**: smoke check 3 on the 8,396-s video on one 80 GB GPU. Fits (no OOM, `gb_peak` ≤ 72 GB) → all 4B videos on one GPU.
    Otherwise → the 9B rule (videos > 4,000 s on two GPUs).
  - 0.8B / 2B: one GPU (2B peak 21.4 GB at 4,243 s, measured; the 8,396-s video adds about 6 GB of cache, **estimate**). If a video
    runs out of memory, the same two-GPU rerun applies.
- Video lists: `data/t001_<size>_1gpu.json` and `data/t001_<size>_2gpu.json`, written before submitting and listed in the report.

### 6.2 Resources (measured on Spartan; everything for 4B/9B and for videos > 4,243 s is an estimate)

Measured per video, mean over the 20 subset videos (mean length 2,681 s, max 4,243 s), seconds of GPU time:

| size | vision | full KV | B1 | peak GPU memory (max, at the 4,243-s video) | GPU | source |
|---|---|---|---|---|---|---|
| 0.8B | 5.1 | 22.2 | 85.9 | 18.7 GB | L40S | `results/r102/s1lvb` video rows, ovo-102 |
| 2B | 9.2 | 23.3 | 85.3 | 21.4 GB | H100 / L40S | `results/r100/s1lvb`, ovo-100 |
| 2B (rerun) | 11.8 | 34.3 | 86.0 | 21.4 GB | L40S | `results/r103/e3/Qwen3.5-2B`, ovo-103 |

Job overhead (model load + CPU frame decoding), from `sacct` elapsed minus the per-read seconds: m100a (10 jobs, 20 videos)
5,945 s elapsed vs 4,152 s of reads → about 90 s per video; m102a (6 jobs) 5,449 s vs 4,044 s → about 70 s per video.

9B vs 2B speed (measured in ovo-99/100 on 55-min long_train streams; long_train is not run in this task): 9B full KV 81 s and B1 stream 159 s per stream on H100 (ovo-99 report,
"每条流平均秒数") vs 2B 55 s and 109 s (ovo-100 table 3) → about 1.5×. 9B full KV peak **53.0 GB** on a 55-min stream
(ovo-99 report; it ran out of memory on L40S and A100 40 GB, so H100 / A100 80 GB only). `docs/spartan.md`: 9B full KV on
videos longer than about 4,000–4,400 s ran out of memory on 80 GB with the older scripts → `MEMC_DEVMAP=balanced` on 2 GPUs.
KV bytes per token from the configs: 0.8B/2B 12,288 B; 4B/9B 32,768 B (8 layers × 4 KV heads × 256 × K,V × bf16). At ~122
tokens/s the 8,396-s video has about 1.02 M tokens → full-KV cache alone ≈ 12.6 GB (0.8B/2B) and ≈ 33.6 GB (4B/9B) (**estimate**).

**Estimate** of GPU-hours, with the two-GPU rule of §6.3 (two reads; per-read time fitted linearly in length on the subset and
extrapolated to the full length distribution, which is 2× beyond the measured range; overhead scaled with length; a two-GPU job
counts as 2× GPU time and is assumed to take the same wall time as one GPU, because the layers run one after the other):

| size | videos to run | reads (vision + full + B1) | overhead | 2-GPU surcharge | total (estimate) |
|---|---|---|---|---|---|
| 0.8B | 83 | 4.6 h (L40S fit) | 1.6–2.6 h | — | ≈ 6–7 GPU-h |
| 2B | 83 | 4.6 h (H100 fit) – 5.8 h (L40S fit) | 2.1–3.4 h | — | ≈ 7–9 GPU-h |
| 4B, fits one GPU | 103 | 5.2–9.8 h (1.0–1.5 × 2B) | ≈ 3.9 h | — | ≈ 9–14 GPU-h |
| 4B, videos > 4,000 s on two GPUs | 103 | 5.2–9.8 h | ≈ 3.9 h | ≈ +6–9 h (64% of seconds) | ≈ 15–23 GPU-h |
| 9B | 103 | 7.8–9.8 h (1.5 × 2B) | ≈ 3.9 h | ≈ +7.5–9 h (64% of seconds on 2 GPUs) | ≈ 19–23 GPU-h |
| sum | | | | | **≈ 41–53 GPU-h** (4B on one GPU) or **≈ 47–61 GPU-h** (4B on two GPUs), + ≈ 3 h smoke (incl. the two-GPU checks); + ≈ 1.5 h per size if §7 forces a rerun of the 20 videos |

Peak memory plan: 0.8B / 2B fit on L40S at 4,243 s (measured); longer videos are not measured (**estimate** + ≈ 6 GB cache at
8,396 s → still under 46 GB). 4B: unmeasured; same KV per token as 9B and ~10 GB lighter weights → schedule like 9B
(A100 80 GB / H100; 2 GPUs for videos > 4,000 s) until smoke check 3 measures it. 9B: H100 / A100 80 GB only; 2 GPUs for the 47
videos > 4,000 s (§6.3).

**No job may be submitted before the user approves this budget** (AGENTS.md §5: one experiment above 20 GPU-hours or a plan above
50 needs the humans' approval). Ask with the two totals above.

## 7. Reusing the 0.8B and 2B subset results

The 20-video results `results/r100/s1lvb` (2B) and `results/r102/s1lvb` (0.8B) were produced by `m100a.py` (2B via
`m100.slurm`, 0.8B via `m102.slurm`, which only set `MEMC_MODEL`). State of the files they import (checked 2026-11-13):

| file | last commit | git blob (HEAD = working copy) | mtime |
|---|---|---|---|
| `m100a.py` | c67d43e | b3a527c770ff | 2026-11-10 02:48 |
| `m100lib.py` | c67d43e | ec947ee0f0c4 | 2026-11-10 02:48 |
| `m90lib.py` | 28e05af | 27386c56b15a | 2026-11-08 00:42 |
| `m78lib.py` | 69889d7 | 75f96714919a | 2026-11-05 22:47 |
| `m38lib.py` | 69889d7 | cc1bc43b0314 | 2026-11-01 18:50 |
| `experiments/memory_splice/memc3.py` | 69889d7 | e423288d0363 | 2026-10-20 18:32 |
| `experiments/memory_splice/memc.py` | c67d43e | 69a3e1f67011 | 2026-11-10 02:46 |
| `r47_seed_index.json` | 69889d7 | 09e66c9f106a | 2026-11-02 23:59 |

The scripts were committed to git only on 2026-11-13, after the runs, so git cannot prove the state at run time; the evidence is
that every mtime is before the first result file (`results/r100/s1lvb` written 2026-11-10 03:39–04:06, `results/r102/s1lvb`
15:01–15:19).

**Rule.** Reuse the 20-video results for a size only if all of these hold; otherwise rerun all 103 videos for that size:
1. `git hash-object` of every file above still equals the blob in the table (and the environment is the same `videoGen`:
   transformers 5.5.4, torch 2.10.0);
2. smoke check 1 passes bitwise (new copy == archived `m100a.py` in one job);
3. the reused rows are taken as they are (`lg.full`, `lg.b1` from the same video row/job).
4B and 9B always run all 103 videos with the new copy. Report in the write-up which sizes reused the subset.

## 8. Analysis and deliverables

Write `an112.py` (model on `an102.py`: loader `lvb()`, bootstrap `boot()`, `scipy.stats.spearmanr`) that prints and writes
`results/rNNN/an112_out.md`:
1. **Main table**: rows 0.8B / 2B / 4B / 9B; columns: full KV right (accuracy %), B1-like right (accuracy %), full − B1 in questions
   with a 95% bootstrap interval over **videos** (10,000 resamples of the 103 videos, sum of per-question differences), and
   Spearman ρ (p) of the per-video (full − B1) / #questions against video length in minutes (length = nC / 60, as ovo-102).
   Also the split ≤ 39 min / > 39 min as in ovo-102 table 2, and a column "on the 314 subset" so the old numbers can be compared.
2. **Per task type**: the same two counts and the difference [CI] for each of the six `task` values, per size.
3. **Per-question file** `results/rNNN/t001_perq.csv`: id, video, task, gt, nC, minutes, size, pred_full, pred_b1, right_full,
   right_b1, source_dir (new run or reused `r100`/`r102`).

Format of the main table (ovo-102 style, filled with the new numbers):

| model | full KV | B1-like | full − B1 [95% CI, videos] | Spearman ρ (p) with length |
|---|---|---|---|---|
| 0.8B | | | | |
| 2B | | | | |
| 4B | | | | |
| 9B | | | | |

## 9. Records

Claim the next free experiment id in `experiments/RUNNING.md` before submitting (AGENTS.md §3), one frozen report
`reports/NN_YYYY-MM-DD_slug.md` with all job ids, ledger row via `results/rNNN/_ledger_row.json` + `check_records.py --freeze`,
update SYNTHESIS only if a conclusion changes. User preferences (reply in Chinese, plain words, include L40S partitions when memory
allows, ask before choosing among options, one number check per experiment): HANDOFF §e.7.

## 10. User decisions (2026-11-13) and what is still open

1. Layers: every size stores details in the first half of its full-attention layers (0.8B / 2B: 3/7/11; 4B / 9B: 3/7/11/15) =
   current `m100a.py` behaviour, no code change (§2).
2. Videos whose full KV does not fit on one 80 GB GPU (9B; 4B if smoke check 3 says so): run on two GPUs (§6.3).
3. long_train: not run; removed from the task.
4. **Open: GPU budget approval** (§6.2: ≈ 41–53 or ≈ 47–61 GPU-h, **estimate**). Status stays "awaiting budget approval" until
   the user approves; then claim an id and start with step 0 and the smoke checks.

## Appendix A. Spartan (SLURM)

Wrapper `m100.slurm` sets `MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-2B`, `PYTHONPATH`, `TRITON_CACHE_DIR` and runs
`$PY $SCRIPT $ARGS`; `m102.slurm` is the same with 0.8B. For 4B/9B make a copy with the model path (do not edit the archived ones).
Example (0.8B / 2B, single GPU, L40S allowed):
```bash
sbatch -J t1a_p0 -p gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt --mem=48G --time=00:40:00 \
  --export=ALL,SCRIPT=m112a.py,ARGS="--vlist data/t001_rest83.json --outdir results/rNNN/Qwen3.5-2B --part 0 --nparts 12" m100.slurm
```
- 9B (and 4B until measured): `-p gpu-h100,gpu-a100` with `--exclude=spartan-gpgpu098` (A100 40 GB), one GPU, for the
  one-GPU list. Two-GPU list: same partitions, `--gres=gpu:2`, `MEMC_DEVMAP=balanced` in the wrapper (pattern:
  `full2gpu.slurm`, which used `-p gpu-a100,gpu-h100 --gres=gpu:2 -c 8 --mem=160G` and `MEMC_DEVMAP=balanced`); preempt partitions
  are fine if the job fits in ~1 h. A 160G host-memory request can wait long in the queue — size it from the first jobs' MaxRSS.
- `--time` = 1.5–2× the measured runtime (subset jobs: m100a 9–11 min, m102a 14–17 min per part); group videos so one job runs
  ~45–55 min; preempt jobs end after ~1 h 06 min and are not requeued — the script skips finished videos, so resubmit the part.
- ARGS must not contain commas (`sbatch --export` splits on them); `--confs full:b1` uses ':'.
- Memory requests: m100a used `--mem=96G`; host RAM for these jobs was not recorded; 48G was enough for comparable 2B reads
  (HANDOFF Appendix A). More in HANDOFF Appendix A (twins on `deeplearn`, submit limits, hold/release).
