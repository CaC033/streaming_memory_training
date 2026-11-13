# T001 — Full LVBench, Qwen3.5 0.8B / 2B / 4B (+ existing 9B): keep-everything (full KV) vs B1-like bounded store

Status: **ready / awaiting budget approval**. Do not submit any job until the user approves the GPU budget (§6.2). Not claimed.
Written 2026-11-13. The user's decisions of 2026-11-13 are listed in §10. Evaluation only: **no training of any kind, and LVBench must
never enter any training data** (user rule).

Read first: [`docs/HANDOFF.md`](../docs/HANDOFF.md) (variables `PROJECT_ROOT`, `MODELS_DIR`, environment, hard-coded paths, Spartan
appendix) and [`AGENTS.md`](../AGENTS.md) (records, claiming an id, smoke rules). All paths are relative to `experiments/ovo_bench/`
unless they start with `experiments/`, `docs/`, `tasks/` or `$`. Every number here is copied from the file named next to it.
Numbers marked **estimate** are extrapolations, not measurements.

## 0. Prior check (AGENTS.md §4.1)

- ovo-100 (`reports/100_2026-11-09_segment_path_on_2b.md`): Qwen3.5-2B, LVBench 20 videos / 314 q: full KV 139, per-head 144,
  B1-like 162, question only 87; full KV − B1-like −23 [−43, −4].
- ovo-102 (`reports/102_2026-11-10_bounded_vs_full_on_0p8b.md`, table `results/r102/an102_out.md`): 0.8B full KV 159, B1-like
  155, +4 [−9, +17], Spearman ρ = −0.06 (p = 0.788). The 9B row there (208 / 181, +27 [+18, +35]) comes from
  `results/r65/an65_perq.csv`, i.e. an older bounded read (ovo-51 store), not the B1 script.
- ovo-103 (`reports/103_2026-11-10_why_2b_full_kv_worse.md`): 2B first-3-layers-keep-all 117, full KV 137, B1-like 160 in one job;
  0.8B 156 / 157 / 153.
- 9B on the full LVBench already exists (§2.1), from two scripts and two sets of jobs: full KV with `ovo_stream4.py`
  (ovo-03 / ovo-18 / ovo-54, 59.3% in `experiments/SYNTHESIS.md` §0.2) and B1 with `m70.py` (ovo-70, 874 / 1,549 = 56.4%,
  SYNTHESIS §2.3). The user decided to reuse them (§10).
- No experiment has run 4B yet. 0.8B and 2B have only the 20-video subset.

## 1. Goal and question

**The question the user wants answered: is "keeping everything (full KV) does worse" something that happens only on 2B?**

Two reads per video, both in the same job, on the **full LVBench (103 videos, 1,549 questions)**:
1. **full KV** ("keep everything"): all tokens kept, block prefill;
2. **B1-like bounded store**: long-term detail entries only in the first half of the full-attention layers (budget moved there), the
   other full-attention layers keep only prompt prefix + recent window; same total entries as 8,192 per layer.

To run: **0.8B, 2B and 4B, all 103 videos each** (on a new machine nothing is reused, §7). **9B is not run**: its row is taken from
existing results (§2.1), 1,533 questions, marked as cross-job / cross-script. On the 20-video subset the sign of full − B1 flips with
size (0.8B +4, 2B −23, old 9B +27; ovo-102 table 2). The only evaluation set is LVBench; long_train is not part of this task.

## 2. Models

| size | run? | local copy on Spartan (`$MODELS_DIR`) | HF repo | layers | full-attention layers | query heads | KV heads × head_dim | hidden |
|---|---|---|---|---|---|---|---|---|
| 0.8B | yes | `Qwen3.5-0.8B` (1.7 GiB) | `Qwen/Qwen3.5-0.8B` | 24 | 3/7/11/15/19/23 (6) | 8 | 2 × 256 | 1024 |
| 2B | yes | `Qwen3.5-2B` (4.3 GiB) | `Qwen/Qwen3.5-2B` | 24 | 3/7/11/15/19/23 (6) | 8 | 2 × 256 | 2048 |
| 4B | yes | **not on Spartan** | `Qwen/Qwen3.5-4B` (2 safetensors shards, 9,332,636,078 bytes on the hub) | 32 | 3/7/11/15/19/23/27/31 (8) | 16 | 4 × 256 | 2560 |
| 9B | **no, reuse** (§2.1) | `Qwen3.5-9B` (19 GiB) | `Qwen/Qwen3.5-9B` | 32 | 3/7/11/15/19/23/27/31 (8) | 16 | 4 × 256 | 4096 |

Sources: local `config.json` files; for 4B the hub `config.json`, fetched 2026-11-13. Other 4B fields: Gated DeltaNet 16 key heads /
32 value heads × 128, conv kernel 4, tied embeddings, vision tower depth 24 → 2560. Rope is the same as the other sizes: theta 1e7,
partial 0.25, mrope [11, 11, 10]. After downloading 4B, re-read these fields from the local `config.json` and stop if they differ.

**Layer rule (user decision, 2026-11-13): for every size, the B1-like store keeps detail entries in the first half of the
full-attention layers.**
- 0.8B and 2B: layers 3/7/11; prefix + recent window only in 15/19/23.
- 4B and 9B: layers 3/7/11/15; prefix + window only in 19/23/27/31.

This is exactly what `m100a.py` already does, so no code change. The scripts take the full-attention layers from the model config
(`FULL`, `memc.py:15`) and set `CONF['b1'] = [2] * (NL // 2) + [0] * (NL - NL // 2)` (`m100a.py:19`). `M100_FAC` is **not** read by
`m100a.py`: it passes `facl=` explicitly, and `M100_FAC` only changes the default of `m100lib.stream100`. For 9B this matches the
established B1 (`m70.py` `FAC['B1'] = [2] * 4 + [0] * 4`, ovo-70).

### 2.1 9B: reuse existing results, do not run (user decision)

Copies are in `tasks/T001_data/9b/` (md5 of copies and originals in `tasks/T001_data/MD5SUMS`; identical).
- **Full KV**: `9b/lvb_main/full_use_b0_M8192_p0..p5.jsonl` + `9b/lvb_topup/full_use_b0_M8192_p0.jsonl` (empty),
  `p0rest`, `p1`, `p2`, `p3` (originals `results/lvb_main/`, `results/lvb_topup/`, script `ovo_stream4.py`, `--cond full --prompt ours
  --align end --M 8192`).
  - Rows with `kind == "q"`: 1,683 rows, 1,533 unique ids. 150 ids appear twice, with identical predictions in every case; dedupe by
    `id`.
  - Correctness: field `correct` (also `pred`, `logits`).
  - Missing: the 16 questions of `QWXlvx1GoTY` (8,396 s).
  - All rows: `prompt = "ours"`, `align = "end"`, `M = 8192`, `n_prefix = 14`.
- **B1**: `9b/r70/an70_perq.csv` (original `results/r70/an70_perq.csv`, script `m70.py`, ovo-70), column `c_B1` (1 = right),
  1,549 rows, 874 right.
- On the 1,533 ids both share: full KV 914 right, B1 866; only full right 157, only B1 right 109. Checked on Spartan 2026-11-13.
- Lead's computation on the same ids, not recomputed here: full − B1 +48 [+19, +77] (10,000 video resamples); Spearman of the
  per-video difference with length −0.05.
- **9B is reported on these 1,533 questions.** The missing 16 are not filled. Note: `results/lvb_topup/full_use_b0_M8192_qwx.jsonl`
  on Spartan holds full KV for exactly those 16 questions, but from yet another script (`ovo_stream6b.py`, two GPUs,
  `full2gpu.slurm`). It is not used.

**Consistency of the 9B scripts with `m100a.py`** (checked in the code 2026-11-13):

| item | `ovo_stream4.py --prompt ours` (9B full) | `m70.py` (9B B1) | `m100a.py` (this task) | same? |
|---|---|---|---|---|
| stream prompt text | `TXT0 = 'The following is a video stream, shown in time order.'` (line 71) | `m38lib.TXT0` | `m38lib.TXT0` | yes |
| chat template | `enable_thinking=False` (line 99) | m38lib | m38lib (`m38lib.py:41`) | yes |
| prompt prefix P | `n_prefix` 14 in every row | m38lib `build_gpu` | 14 (`results/r102/s1lvb` rows) | yes |
| frames | 2 fps, times k + 0.0 / k + 0.5 s, `dims(w, h, 98, 112)`, `VideoMetadata(fps=2.0)` (lines 82–101) | m38lib `Vid`/`build_inp` | m38lib | yes |
| question suffix | `memc.answer`: "\n" + question + "\nA. …" + "\nAnswer with the option's letter from the given choices directly." + post | `m38lib.suffix` (same string) | `m38lib.suffix` | yes |
| letter score | logsumexp of the logits of "X" and " X" for A–E, first 4 kept (`memc.py:96–102`) | `m38lib.lscore` (A–D) | `m38lib.lscore` | yes (same values) |
| question position | stream end (`at` = nvis(realtime) − 1; realtime = video duration for all 1,549, `check_lvb_files.py`) | stream end | stream end | yes |
| question file | 1,114 rows from `data/lvb_mcq76_stream.jsonl`, 569 from `data/lvb_full_stream.jsonl` | `lvb_full_stream.jsonl` | `lvb_full_stream.jsonl` | yes (the 1,114 rows equal the full file except `realtime`/`duration` rounded at 1e-6 in 220 rows; same `nvis`) |
| **full-KV encoding** | **one forward per 1-s chunk** (stream loop, `WN = INF`, lines 185–195) | — | **block prefill of 48 chunks** (`m90lib.full_encode`) | **no** (same causal attention, different kernel batching: numerical differences) |
| **answer-pass attention** | model default (`flash_attention_2`) via `memc.answer` | explicit-mask patch `attn65` | explicit-mask SDPA patch (`m90lib.attn90`) | **no** (numerical only) |
| B1 store | — | `m70.stream_layers`, `FAC['B1']`, `--recent 1024 --M 8192` | `m100lib.stream100` | different implementation of the same rule; not compared bitwise |

So prompt text, P = 14, letter scoring and 2 fps agree. The 9B row is cross-script for three reasons:
1. full KV is encoded chunk by chunk instead of in 48-chunk blocks;
2. the answer-pass attention kernel differs;
3. B1 comes from `m70.py`, not `stream100`.

Separate runs of the same read already differ by a few answers (§6), so treat the 9B row as approximate and label it in every table.

## 3. Fixed settings (copied from the code and reports; do not change; verbatim code in Appendix B)

- Frozen model, bf16. Encoding uses `attn_implementation='flash_attention_2'` (`memc.py:12`). The answer pass goes through the SDPA
  patch of `m78lib`/`m90lib` (ovo-103: "编码 flash_attention_2 bf16，答题 SDPA bf16").
- Chat template with `enable_thinking=False` (`m38lib.py:41`). Stream prompt text: "The following is a video stream, shown in
  time order." (`m38lib.TXT0`). Prompt prefix P = 14 tokens on 0.8B/2B (`results/r102/s1lvb/*.jsonl` video rows, `lay[].P`).
- Frames: 2 fps, 1-s chunks, 2 frames per chunk, chunk timestamps k + 0.25 s.
  - Frames are decoded with decord at (k + 0.0, k + 0.5) s (`m38lib.Vid`).
  - Frame size comes from `dims(w, h)`: 98–112 visual tokens per chunk at the video's aspect ratio (32-px patches).
  - About 122.0 tokens per second of video on average (`results/r100/s1lvb`, full_tokens / nC).
- Video length per video: `nC` = `nvis(max realtime of its questions)` (align "end"). All questions of a video are asked at the
  stream end position (`maxpos(S, nC − 1)`).
- Budget and B1 store:
  - 8,192 entries per full-attention layer, including the prompt prefix and the recent window (`m90lib.MBUD = 8192`, `WN = 1024`;
    per-chunk schedule `min(8192, tokens so far)`).
  - The recent window holds whole 1-s chunks: 984 entries at the end on the subset.
  - Retention score = per (layer, KV head) later-use attention (`m100lib.stream100`).
  - Seed per video from `r47_seed_index.json` (covers all 103 videos).
- Full KV: `m90lib.full_encode(S, VCc, block=48)` (block prefill of 48 chunks).
- Answer:
  - LVBench suffix: "\n" + question + "\nA. …\nD. …" + "\nAnswer with the option's letter from the given choices directly." +
    assistant start (`m38lib.suffix`).
  - Score per letter = logsumexp of the logits of the "X" and " X" tokens (`m38lib.lscore`); prediction = argmax over A–D.

## 3A. Setting up a new machine from scratch (in this order)

The machine is assumed to have nothing: no code, no models, no data. Nothing below has been run end to end on a machine other than
Spartan; the commands follow the files cited.

1. **Code.** `git clone https://github.com/RenaGao/streaming_memory_training.git $PROJECT_ROOT`. The repository is **private**:
   the GitHub account needs read access from the owner (RenaGao), and https cloning needs a personal access token (or ssh key).
   - The Gated DeltaNet kernels (`fla`) are not in git; on Spartan they sit in `experiments/lvu_oracle_ecbench/pylib/` (git-ignored).
   - That copy is the **unmodified PyPI release**: `flash-linear-attention==0.5.2` plus its dependency `fla-core==0.5.2`, both
     `py3-none-any` wheels, installed by pip. All 475 files with a hash in the two `RECORD` files (320 + 155) match their sha256, and
     no `.py` file outside the RECORDs exists (checked 2026-11-13).
   - So **install it with pip** (step 2); no tarball is needed. Do **not** set `PYTHONPATH` to `pylib` on the new machine.
2. **Python environment** (versions from Spartan `videoGen`, `pip list`): Python 3.10.20, torch 2.10.0+cu128, torchvision 0.25.0,
   transformers 5.5.4, triton 3.6.0, flash_attn 2.8.3, flash-linear-attention 0.5.2 / fla-core 0.5.2, decord 0.6.0,
   huggingface_hub 1.11.0, accelerate 1.13.0, tokenizers 0.22.2, safetensors 0.7.0, qwen-vl-utils 0.0.14, einops 0.8.0, av 13.1.0,
   pillow 10.2.0, numpy 1.26.3, scipy 1.14.1, pandas 2.2.3, pyarrow 23.0.0.
   ```bash
   python3.10 -m venv $PROJECT_ROOT/.venv && source $PROJECT_ROOT/.venv/bin/activate
   pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
   pip install transformers==5.5.4 triton==3.6.0 accelerate==1.13.0 huggingface_hub==1.11.0 tokenizers==0.22.2 safetensors==0.7.0 \
       flash-linear-attention==0.5.2 fla-core==0.5.2 decord==0.6.0 qwen-vl-utils==0.0.14 einops==0.8.0 av==13.1.0 pillow==10.2.0 \
       numpy==1.26.3 scipy==1.14.1 pandas==2.2.3 pyarrow==23.0.0
   pip install flash-attn==2.8.3 --no-build-isolation   # must match torch 2.10 + CUDA 12.8 (prebuilt wheel or local build)
   ```
   - The fla/Triton backward fails on H100 (HANDOFF §e.3). That only matters for training; this task is forward only.
   - `causal-conv1d` is not installed on Spartan either. Every job log prints transformers' "fast path is not available … Falling
     back to torch implementation" warning; all earlier results ran with it.
3. **Models** (HF; 9B not needed):
   ```bash
   export MODELS_DIR=/path/to/models HF_HOME=/path/to/hf_cache
   for m in Qwen3.5-0.8B Qwen3.5-2B Qwen3.5-4B; do hf download Qwen/$m --local-dir $MODELS_DIR/$m; done
   ```
   Sizes: 0.8B 1.7 GiB, 2B 4.3 GiB (Spartan `du`), 4B 9,332,636,078 bytes (hub). Total about 16 GB.
4. **LVBench videos.** Download the 14 parts of HF dataset `AIWinter/LVBench`, `all_videos_split.zip.001`–`.014`: 13 parts of
   4,698,669,056 B + 721,598,004 B = 61,804,295,732 B (hub file list).
   - The parts are a plain byte split of one zip. `prep_videos.py` reads zip members at absolute offsets across the parts and finds
     the local header `PK\x03\x04` there, so concatenating them gives the zip.
   - Members are named `all_videos/<video_rel>.mp4` (`experiments/lvu_oracle_ecbench/data/lvb_entries.json`, field `fn`).
   - On Spartan the 103 videos take 61.97 GB (10^9 B).
   ```bash
   export LVB_ZIP=/scratch/lvbench_zip LVB_ROOT=/data/lvbench
   hf download AIWinter/LVBench --repo-type dataset --include "all_videos_split.zip.*" --local-dir $LVB_ZIP
   cat $LVB_ZIP/all_videos_split.zip.0* > $LVB_ROOT/lvbench_all_videos.zip && rm -r $LVB_ZIP
   (cd $LVB_ROOT && unzip -q lvbench_all_videos.zip && rm lvbench_all_videos.zip)
   # if unzip complains about zip64, use: python -m zipfile -e lvbench_all_videos.zip .
   export LVBENCH_DIR=$LVB_ROOT/all_videos      # contains <video_rel>.mp4; expect 103 files
   hf download lmms-lab/LVBench data/train-00000-of-00001.parquet --repo-type dataset --local-dir $LVB_ROOT/meta   # 170,459 B
   ```
   - Disk: parts 61.8 GB, then the concatenated zip 61.8 GB, then videos 62.0 GB. The peak is about 124 GB: parts + zip during
     `cat`, then zip + videos during `unzip`.
   - Time depends on bandwidth: 61.8 GB is about 10 min at 100 MB/s and about 1.7 h at 10 MB/s. The only measurement is from
     Spartan, which read members with HTTP range requests (`prep_videos.py`) at 3.3–3.6 MB/s per stream
     (`experiments/lvu_oracle_ecbench/logs/prep0_*.out`: 362.7 MB in 100 s, 207.2 MB in 63 s). That would be about 5 h single
     stream; `hf download` fetches parts in parallel.
   - Alternative without the full zip: `experiments/lvu_oracle_ecbench/prep_videos.py <shard> <nshards>` extracts members by range
     request. It needs `data/lvb_entries.json` and the missing-video entry lists in that folder (76 + 27 entries = 103), and it also
     writes 1-fps copies (not needed).
5. **Question files.** `experiments/ovo_bench/data/` is git-ignored, so the files are provided in `tasks/T001_data/` (`git add -f`):
   - `lvb_full_stream.jsonl`: the Spartan file with the absolute `video` field removed (keeps `video_rel`).
   - `qsel51.json`: verbatim; it contains no paths.
   - Rebuild the file the scripts read (`m38lib.py:10` reads `data/lvb_full_stream.jsonl`; `Vid` opens `x['video']`):
     ```bash
     mkdir -p $PROJECT_ROOT/experiments/ovo_bench/data
     python $PROJECT_ROOT/tasks/T001_data/restore_lvb.py $PROJECT_ROOT/tasks/T001_data/lvb_full_stream.jsonl \
            $PROJECT_ROOT/experiments/ovo_bench/data/lvb_full_stream.jsonl $LVBENCH_DIR
     cp $PROJECT_ROOT/tasks/T001_data/qsel51.json $PROJECT_ROOT/experiments/ovo_bench/data/
     ```
   - `restore_lvb.py` inserts `video = <LVBENCH_DIR>/<video_rel>.mp4` after `track` and writes UTF-8 without escaping. With the
     Spartan directory it reproduces the original byte for byte (md5 `0e76843b86ebc06829b35713dbcc126a`, `tasks/T001_data/MD5SUMS`).
   - No generator script for these two files was found.
   - Check against the HF metadata and the downloaded videos:
     `python tasks/T001_data/check_lvb_files.py tasks/T001_data/lvb_full_stream.jsonl $LVB_ROOT/meta/data/train-00000-of-00001.parquet $LVBENCH_DIR`.
     It checks 1,549 questions and 103 videos in both files, and per id: video, question stem, options, answer letter, `task` ∈
     `question_type`, evidence `time_reference` = (`ev_a`, `ev_b`), and `realtime` = decord duration ± 1 s. It also prints the
     per-task counts.
   - On Spartan (2026-11-13) it gave `questions 1549 videos 103`, per task {entity recognition 560, event understanding 526, key
     information retrieval 196, reasoning 147, temporal grounding 65, summarization 55}, `mismatches 0`.
6. **Results of earlier runs are not available** on a new machine (`results/` is git-ignored). Consequences are in §7. The 9B files
   needed for the analysis are in `tasks/T001_data/9b/` (§2.1).
7. **Hardware.**
   - Disk: models about 16 GB + videos 62 GB + up to 62 GB temporary for the zip + results (small: one jsonl of a few KB per video) →
     **at least 160 GB free**, 200 GB to be safe.
   - GPUs: **0.8B / 2B** need ≥ 24 GB. Measured peak 18.7 / 21.4 GB at the 4,243-s video. For the longest videos (up to 8,396 s)
     the **estimate** is about 6 GB more cache (≈ 28 GB for 2B), so prefer ≥ 40 GB cards (L40S 48 GB, A100) or first run the
     longest video `QWXlvx1GoTY` as a smoke test on the 24-GB card.
   - **4B**: 80 GB cards (A100 80 GB / H100); videos whose full KV does not fit go on two GPUs (§6.3).

## 4. Data (paths in the repo layout; on a new machine after §3A)

- Questions: `data/lvb_full_stream.jsonl`, 1,549 rows, 103 videos.
  - Fields: `id, task, track, video (absolute path), video_rel, realtime, duration, fps, w, h, question, options, gt, gt_letter,
    ev_a, ev_b, in76`.
  - Task types (field `task`): entity recognition 560, event understanding 526, key information retrieval 196, reasoning 147,
    temporal grounding 65, summarization 55.
  - Stream lengths: 1,809–8,396 s, median 3,664 s, total 415,913 s. 47 videos (267,312 s, 64% of all seconds) are longer than
    4,000 s; the longest is `QWXlvx1GoTY` (8,396 s).
- 20-video subset: `data/qsel51.json` (`videos` = 20 ids; their 314 questions; 53,622 s). The other 83 videos have 1,235 questions
  and 362,291 s.
- Videos: Spartan `experiments/lvu_oracle_ecbench/data/videos_raw/<video_rel>.mp4` (all 103, 61.97 GB); new machine
  `$LVBENCH_DIR/<video_rel>.mp4`. Not needed: WeMM vectors, any `results/r1xx/tiles`.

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

The archived `m100a.py` (ovo-100/102) runs four reads and has **no video-list argument**: it reads the 20 ids from
`data/qsel51.json` (`m100a.py:13`). AGENTS.md says never to edit an archived script a report cites, so create a **copy under a new
name** (e.g. `m112a.py`, using your claimed id) with only these changes:
1. `--vlist <json>`: a JSON list of video ids (default: `data/qsel51.json` `videos`). Keep the same length-balanced split as now
   (`need` = stream length, greedy assignment over `--nparts`, `--part i`).
2. `--confs` (default `full:b1`): which reads to run. Keep the code path of each read byte-identical to `m100a.py`:
   `full` = `full_encode`; `b1` = `stream100(..., facl=[2]*(NL//2)+[0]*(NL-NL//2))`. Do not run `perhead` or `qonly`.
3. Same output format as `m100a.py`: one file per video, written via `.tmp` + `os.replace`, skipped if it exists.
   `<outdir>/<video>.jsonl` holds:
   - one row per question: `{"kind": "q", "id", "video", "task", "gt", "nC", "lg": {"full": [4 letter scores], "b1": [...]}}`;
   - one video row: `{"kind": "video", "video", "nC", "full_tokens", "sec": {"vision", "full", "b1"}, "info": {"b1": {"lay",
     "budget", "entries"}}, "gb_peak", "gpu", "smoke"}`.
4. Recording only: add `model`, `FULL`, `CONF`, the script md5 and `gb_peak` per CUDA device to the video row.

The copy needs an independent code review against `m100a.py` and Appendix B before any GPU job (AGENTS.md §4.4).
Video list: `data/t001_all103.json` (all 103 ids, sorted).

## 6. How to run (environment-independent)

```bash
cd $PROJECT_ROOT/experiments/ovo_bench
export TRITON_CACHE_DIR=/tmp/triton_$USER HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DECORD_EOF_RETRY_MAX=40960
# Spartan only (vendored fla): export PYTHONPATH=$PROJECT_ROOT/experiments/lvu_oracle_ecbench/pylib
# one command per (size, part); both reads of a video run inside the same process
for m in Qwen3.5-0.8B Qwen3.5-2B Qwen3.5-4B; do
  MEMC_MODEL=$MODELS_DIR/$m python m112a.py --vlist data/t001_all103.json --confs full:b1 \
      --outdir results/rNNN/$m --part 0 --nparts 12      # repeat for --part 1..11 (in parallel on several GPUs)
done
# two-GPU videos (§6.3): same command with two visible GPUs and its own video list
MEMC_DEVMAP=balanced CUDA_VISIBLE_DEVICES=0,1 MEMC_MODEL=$MODELS_DIR/Qwen3.5-4B python m112a.py \
    --vlist data/t001_4B_2gpu.json --confs full:b1 --outdir results/rNNN/Qwen3.5-4B --part 0 --nparts 4
```
- Splitting: by video only (`--part/--nparts`). Never split the two reads of one video across jobs: separate runs of the same read
  differ. 2B reruns changed 7 (full) and 10 (B1) of 314 answers, and right counts differed by 2 each; 0.8B changed 7 and 6
  (ovo-103 table 4 notes).
- Merging: glob `<outdir>/*.jsonl`, keep rows with `kind == "q"`, use only `lg.full` / `lg.b1`, and check 1,549 unique ids per size.

### 6.1 Smoke checks (one short job each, outputs under a path containing `smoke`)

1. **Identity**: on the shortest subset video (`--smoke 3` picks it), run archived `m100a.py --smoke 3` and the new copy in the
   **same job** on 2B. `lg.full` and `lg.b1` must be bitwise equal. This is the check that the copy matches Appendix B.
2. **Budget**: `info.b1.budget.over_base_max == 0`. Entries per layer at the stream end:
   - 6-layer models: `[15386, 15386, 15386, 998, 998, 998]` = 6 × 8,192 (ovo-100 report, `results/r102/s1lvb` video rows);
   - 8-layer models (4B): expect 4 × 15,386 + 4 × 998 = 8 × 8,192 if P = 14 and the window is 984 (check P on 4B).
3. **Memory**: 4B on the longest video `QWXlvx1GoTY` (8,396 s), full + B1, on **one** 80 GB GPU; record `gb_peak`. This decides
   4B single vs two GPUs (§6.3). On a 24-GB card, run the same for 2B.
4. **Two-GPU identity** (only if two GPUs are used): on the shortest subset video, run the new copy once on one GPU and once with
   `MEMC_DEVMAP=balanced` on two GPUs, in the same job. `lg.full` and `lg.b1` must agree. Bitwise is expected; if not bitwise,
   report the max letter-score difference and the number of changed answers before going on.
   - The B1 path (`stream100`) has **never been run with `MEMC_DEVMAP=balanced`**. The only earlier two-GPU runs were full KV with
     `ovo_stream6b.py` (`full2gpu.slurm`, 9B).
   - `stream100` builds index tensors on `DEV = 'cuda'` (= cuda:0) and gathers every full-attention layer's cache with them
     (Appendix B.6). If a layer's cache sits on cuda:1, this can fail with a device-mismatch error.
   - If it fails, the copy may move each index to `Lr.keys.device`. That is a code change: it needs review and must pass checks 4
     and 1 again.

### 6.2 Resources and budget (measured on Spartan; everything for 4B and for videos > 4,243 s is an estimate)

Measured per video, mean over the 20 subset videos (mean length 2,681 s, max 4,243 s), seconds of GPU time:

| size | vision | full KV | B1 | peak GPU memory (max, at the 4,243-s video) | GPU | source |
|---|---|---|---|---|---|---|
| 0.8B | 5.1 | 22.2 | 85.9 | 18.7 GB | L40S | `results/r102/s1lvb` video rows, ovo-102 |
| 2B | 9.2 | 23.3 | 85.3 | 21.4 GB | H100 / L40S | `results/r100/s1lvb`, ovo-100 |
| 2B (rerun) | 11.8 | 34.3 | 86.0 | 21.4 GB | L40S | `results/r103/e3/Qwen3.5-2B`, ovo-103 |

Job overhead (model load + CPU frame decoding) = `sacct` elapsed minus the per-read seconds:
- m100a (10 jobs, 20 videos): 5,945 s elapsed vs 4,152 s of reads → about 90 s per video;
- m102a (6 jobs): 5,449 s vs 4,044 s → about 70 s per video.

KV bytes per token, from the configs: 0.8B/2B 12,288 B; 4B 32,768 B (8 layers × 4 KV heads × 256 × K,V × bf16). The 8,396-s video
has 1,031,612 tokens (9B full-KV row in `results/lvb_topup/full_use_b0_M8192_qwx.jsonl`). The full-KV cache alone is therefore
≈ 12.7 GB for 0.8B/2B and ≈ 33.8 GB for 4B (**estimate**).

For speed scaling from 9B to 2B on 55-min long_train streams (measured in ovo-99/100; long_train is not run here): 9B full KV 81 s
and B1 stream 159 s per stream on H100 (ovo-99 report) vs 2B 55 s and 109 s (ovo-100 table 3), about 1.5×. 4B is assumed to be
1.0–1.5× 2B.

**Estimate** of GPU-hours. All three sizes run all 103 videos (new machine; §7). Assumptions:
- per-read time fitted linearly in length on the subset and extrapolated to the full length distribution, which goes 2× beyond the
  measured range;
- overhead 70–90 s per video, unscaled up to scaled with length;
- a two-GPU job counts as 2× GPU time at the same wall time.

| size | videos | reads (vision + full + B1) | overhead | two-GPU surcharge | total (estimate) |
|---|---|---|---|---|---|
| 0.8B | 103 | 5.2 h (L40S fit) | 2.0–3.0 h | — | ≈ 7–8 GPU-h |
| 2B | 103 | 5.2 h (H100 fit) – 6.6 h (L40S fit) | 2.6–3.9 h | — | ≈ 8–10.5 GPU-h |
| 4B, fits one GPU | 103 | 5.2–9.8 h (1.0–1.5 × 2B) | 2.6–3.9 h | — | ≈ 8–14 GPU-h |
| 4B, videos > 4,000 s on two GPUs | 103 | 5.2–9.8 h | 2.6–3.9 h | ≈ +5–9 h (64% of seconds) | ≈ 13–23 GPU-h |
| 9B | 0 (reused) | — | — | — | 0 |
| **sum** | | | | | **≈ 23–32 GPU-h** (4B on one GPU) or **≈ 28–41 GPU-h** (4B on two GPUs); + ≈ 2 h smoke (+ ≈ 1 h if the two-GPU checks are needed) |

On Spartan, if §7 allows reusing the 20 subset videos for 0.8B / 2B, subtract about 1.5 GPU-h for each of those sizes.

**No job may be submitted before the user approves this budget.** AGENTS.md §5 requires the humans' approval for one experiment
above 20 GPU-hours. Ask with the two totals above.

### 6.3 Two GPUs for videos whose full KV does not fit (user decision)

- How: set `MEMC_DEVMAP=balanced` and make exactly two GPUs visible (`CUDA_VISIBLE_DEVICES=0,1`, or `--gres=gpu:2` on SLURM).
  - The variable is read in `experiments/memory_splice/memc.py:11` and passed as `device_map=` to
    `AutoModelForImageTextToText.from_pretrained`, so accelerate splits the layers over all visible GPUs.
  - Both reads of the video stay in that one job.
- "Does not fit" rule, applied to full KV (the larger read): a video goes to two GPUs if one 80 GB GPU (A100 80 GB / H100) runs out of
  memory on it (CUDA out of memory), or if its single-GPU `gb_peak` (allocated) is above 72 GB. The 72 GB is 90% of 80 GB; the margin
  is there because allocated memory under-counts the allocator's reserved memory.
  - **4B**: run smoke check 3 on the 8,396-s video on one 80 GB GPU. If it fits (no OOM, `gb_peak` ≤ 72 GB), all 4B videos run on
    one GPU. Otherwise the 47 videos longer than 4,000 s go to two GPUs from the start. `docs/spartan.md` reports 9B full KV running
    out of memory on 80 GB above about 4,000–4,400 s, and 4B has the same KV size per token as 9B. The remaining videos run on one
    GPU, and any that runs out of memory is rerun on two (finished videos are skipped).
  - **0.8B / 2B**: one GPU. If a video runs out of memory, the same two-GPU rerun applies.
- Video lists: `data/t001_<size>_1gpu.json` and `data/t001_<size>_2gpu.json`, written before submitting and listed in the report.

## 7. Reusing earlier 0.8B / 2B subset results — only on Spartan, never on a new machine

**On a new machine, do not reuse anything: 0.8B, 2B and 4B run all 103 videos** (the budget in §6.2 assumes this). Rule 1 below
cannot hold (different environment), and `results/` is not there.

On Spartan, the 20-video results `results/r100/s1lvb` (2B) and `results/r102/s1lvb` (0.8B) were produced by `m100a.py`. 2B ran via
`m100.slurm` and 0.8B via `m102.slurm`; both wrappers only set `MEMC_MODEL`. State of the files they import (checked 2026-11-13;
md5 in Appendix B):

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

The scripts were committed to git only on 2026-11-13, after the runs, so git cannot prove their state at run time. The evidence is
that every mtime is before the first result file (`results/r100/s1lvb` written 2026-11-10 03:39–04:06, `results/r102/s1lvb`
15:01–15:19).

Reuse rule on Spartan (all must hold; otherwise rerun all 103 videos for that size):
1. `git hash-object` of every file above still equals the blob in the table, and the environment is the same `videoGen`
   (transformers 5.5.4, torch 2.10.0);
2. smoke check 1 passes bitwise;
3. reused rows are taken as they are (`lg.full`, `lg.b1` from the same video row / job).

## 8. Analysis and deliverables

Write `an112.py`, modelled on `an102.py` (loader `lvb()`, bootstrap `boot()`, `scipy.stats.spearmanr`). It prints and writes
`results/rNNN/an112_out.md`. It reads the new per-video files for 0.8B / 2B / 4B and, for 9B, `tasks/T001_data/9b/`: full KV =
deduplicated `correct` by `id`; B1 = `c_B1`; restricted to the 1,533 shared ids.
1. **Main table**: rows 0.8B / 2B / 4B / 9B. Columns:
   - full KV right (accuracy %) and B1-like right (accuracy %);
   - full − B1 in questions, with a 95% bootstrap interval over **videos** (10,000 resamples, sum of per-question differences);
   - Spearman ρ (p) of the per-video (full − B1) / #questions against video length in minutes (length = nC / 60, as ovo-102);
   - the ≤ 39 min / > 39 min split as in ovo-102 table 2.

   **The 9B row is labelled "existing results, cross-job / cross-script (ovo_stream4 full KV, m70 B1), 1,533 q"** (§2.1). For
   comparison, add a second block with 0.8B / 2B / 4B restricted to the same 1,533 ids.
2. **Per task type**: the two counts and the difference [CI] for each of the six `task` values, per size.
3. **Per-question file** `results/rNNN/t001_perq.csv`: id, video, task, gt, nC, minutes, size, pred_full, pred_b1, right_full,
   right_b1, source (new run / `9b existing`).

Main table layout:

| model | questions | full KV | B1-like | full − B1 [95% CI, videos] | Spearman ρ (p) with length | note |
|---|---|---|---|---|---|---|
| 0.8B | 1,549 | | | | | this task |
| 2B | 1,549 | | | | | this task |
| 4B | 1,549 | | | | | this task |
| 9B | 1,533 | 914 | 866 | +48 [+19, +77] (lead) | −0.05 (lead) | existing results, cross-job / cross-script |

## 9. Records

Before submitting, claim the next free experiment id in `experiments/RUNNING.md` (AGENTS.md §3). Write one frozen report
`reports/NN_YYYY-MM-DD_slug.md` with all job ids, and a ledger row via `results/rNNN/_ledger_row.json` + `check_records.py --freeze`.
Update SYNTHESIS only if a conclusion changes. For user preferences (reply in Chinese, plain words, include L40S partitions when
memory allows, ask before choosing among options, one number check per experiment), see HANDOFF §e.7.

## 10. User decisions (2026-11-13) and what is still open

1. Layers: every size stores details in the first half of its full-attention layers (0.8B / 2B: 3/7/11; 4B / 9B: 3/7/11/15). This is
   the current `m100a.py` behaviour, so no code change (§2).
2. Videos whose full KV does not fit on one 80 GB GPU: run on two GPUs (§6.3).
3. long_train: not run; removed from the task.
4. 9B: reuse the existing full-KV (`ovo_stream4.py`) and B1 (`m70.py`) results on 1,533 questions; do not run 9B and do not download
   it (§2.1).
5. New machine: no reuse of earlier 0.8B / 2B subset results; all 103 videos for 0.8B, 2B and 4B (§7).
6. **Open: GPU budget approval** (§6.2: ≈ 23–32 or ≈ 28–41 GPU-h, **estimate**). Status stays "awaiting budget approval" until the
   user approves. Then claim an id and start with §3A, step 0 and the smoke checks.

## Appendix A. Spartan (SLURM)

- Wrappers: `m100.slurm` sets `MEMC_MODEL=/data/gpfs/projects/punim2888/models/Qwen3.5-2B`, `PYTHONPATH` (vendored fla) and
  `TRITON_CACHE_DIR`, then runs `$PY $SCRIPT $ARGS`. `m102.slurm` is the same with 0.8B. For 4B make a copy with the 4B path; do not
  edit the archived ones.
- Example (0.8B / 2B, single GPU, L40S allowed):
  ```bash
  sbatch -J t1a_p0 -p gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt --mem=48G --time=00:40:00 \
    --export=ALL,SCRIPT=m112a.py,ARGS="--vlist data/t001_all103.json --outdir results/rNNN/Qwen3.5-2B --part 0 --nparts 12" m100.slurm
  ```
- 4B:
  - one-GPU list: `-p gpu-h100,gpu-a100` with `--exclude=spartan-gpgpu098` (A100 40 GB);
  - two-GPU list: same partitions, `--gres=gpu:2`, `MEMC_DEVMAP=balanced` in the wrapper. Pattern: `full2gpu.slurm`, which used
    `-p gpu-a100,gpu-h100 --gres=gpu:2 -c 8 --mem=160G` and `MEMC_DEVMAP=balanced`.
  - Preempt partitions are fine if the job fits in about 1 h. A 160G host-memory request can wait long in the queue; size it from
    the first jobs' MaxRSS.
- `--time` = 1.5–2× the measured runtime (subset jobs: m100a 9–11 min, m102a 14–17 min per part). Group videos so one job runs about
  45–55 min. Preempt jobs end after about 1 h 06 min and are not requeued; the script skips finished videos, so resubmit the part.
- ARGS must not contain commas (`sbatch --export` splits on them); `--confs full:b1` uses ':'.
- Memory requests: m100a used `--mem=96G`. Host RAM for these jobs was not recorded; 48G was enough for comparable 2B reads
  (HANDOFF Appendix A). More in HANDOFF Appendix A (twins on `deeplearn`, submit limits, hold/release).

## Appendix B. Reference code: B1-like detail store and full KV (verbatim)

Copied verbatim from the Spartan checkout on 2026-11-13: no rewriting, no omissions inside a range. Line numbers refer to the
file at the git blob given. **A new script (e.g. `m112a.py`) must give bitwise the same letter scores as this code; smoke check 1
(§6.1) verifies exactly that** by running archived `m100a.py` and the copy in one job.

Whole-file md5 and git blob of every file excerpted (the chain imported by `m100a.py`):

| file | lines | md5 | git blob |
|---|---|---|---|
| `experiments/ovo_bench/m100a.py` | 50 | `60aa8028c818458782a46e645621ad2b` | `b3a527c770ffa6edbc70740bfc6443f38473ece4` |
| `experiments/ovo_bench/m100lib.py` | 90 | `28083706d80cd5ac3d0abf8af842c7ba` | `ec947ee0f0c4e68d2c35edf48dcd7ee2ba19fd1c` |
| `experiments/ovo_bench/m90lib.py` | 218 | `9bc3581e4cbbbb045944790c31c709f6` | `27386c56b15a30ab1a0950b48a36b274f8c69842` |
| `experiments/ovo_bench/m78lib.py` | 72 | `25731dda693729e57f75e06daf3d78d8` | `75f96714919a57aba41506d77ebcc498f37d22ab` |
| `experiments/ovo_bench/m38lib.py` | 164 | `63fce2c1f740b9765d201f73ff85686f` | `cc1bc43b03149a230dcf3a5802b0c644b90af0ed` |
| `experiments/memory_splice/memc3.py` | 104 | `3307da6ec41f18c09202e023ac95370f` | `e423288d03639b28bffd5a41d237a61a6835ef17` |
| `experiments/memory_splice/memc.py` | 259 | `be42c405b9145c9fd0a952a052e654a3` | `69a3e1f67011db4043c507e36b51c4134e230420` |

Import chain: `m100a.py` → `m100lib` → `m90lib` → `m78lib` → `m38lib` → `memory_splice/memc3` → `memory_splice/memc`.
Parts not excerpted (DeltaNet chunk-state patch `memc.py` 18–40, segment/projector code, other reads) are in the same files at the
blobs above.

Device placement: `DEV = 'cuda'` (`memc.py:9`); model placement from `MEMC_DEVMAP` (`memc.py:11–12`). In `stream100`, the tensors
created on `DEV` are at `m100lib.py` lines 19, 20, 23, 26, 27, 30, 48, 52, 53, 55 and 56; the per-layer cache gather at lines 56–58
uses those indices (relevant for two GPUs, §6.1 check 4).

### B.1 Model loading, device placement, full-attention layers, letter tokens, hidden-state capture, input building, chunk forward

`experiments/memory_splice/memc.py` lines 7–17 (blob `69a3e1f67011`, file md5 `be42c405b9145c9fd0a952a052e654a3`):

```python
MODEL = os.environ.get('MEMC_MODEL', '/data/gpfs/projects/punim2888/models/Qwen3.5-9B')   # ovo-100: env override (default unchanged)
VIDEOS = 'data/nextqa/NExTVideo'
LETTERS = 'ABCDE'; DEV = 'cuda'
proc = AutoProcessor.from_pretrained(MODEL)
_DM = os.environ.get('MEMC_DEVMAP', 'cuda')   # 'balanced': split layers over all visible GPUs (long full-KV runs)
model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map=_DM).eval()
for _p in model.parameters(): _p.requires_grad_(False)
lm = model.model.language_model
LT = model.config.text_config.layer_types; FULL = [i for i, t in enumerate(LT) if t == 'full_attention']
VTOK = model.config.video_token_id; VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS}
```

`experiments/memory_splice/memc.py` lines 41–45 (blob `69a3e1f67011`, file md5 `be42c405b9145c9fd0a952a052e654a3`):

```python
# ---- capture inputs of full-attention layers (post input_layernorm hidden states)
CAP = {'on': False, 'H': {}}
def _pre(mod, args, kwargs):
    if CAP['on']: CAP['H'][mod.layer_idx] = kwargs['hidden_states'][0].detach()
for li in FULL: lm.layers[li].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)
```

`experiments/memory_splice/memc.py` lines 72–95 (blob `69a3e1f67011`, file md5 `be42c405b9145c9fd0a952a052e654a3`):

```python
def build_gpu(B):
    inp = B['inp']; ids = inp['input_ids'][0]
    pos, _ = model.model.get_rope_index(inp['input_ids'].to(DEV), inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vend = (ids == VEND).nonzero().squeeze(1).tolist(); grid = inp['video_grid_thw']
    ends, j = [], 0
    for g in grid: j += int(g[0]); ends.append(vend[j - 1])
    P = int((ids == VSTART).nonzero()[0])
    while P > 0 and '<' not in proc.tokenizer.decode([int(ids[P - 1])]): P -= 1
    P -= 1
    spans = [(P if k == 0 else ends[k - 1] + 1, ends[k] + 1) for k in range(B['nchunks'])]
    return dict(ids=ids.to(DEV), pos=pos, spans=spans, P=P, pv=inp['pixel_values_videos'], grid=grid, offs=np.cumsum([0] + grid.prod(-1).tolist()),
                post=B['post'], ev=B['ev'], ev_chunks=B['ev_chunks'], VC={})
def vis(S, k):
    if k not in S['VC']:
        pv = S['pv'][S['offs'][k]:S['offs'][k + 1]].to(DEV)
        with torch.no_grad(): vo = model.model.get_video_features(pv, S['grid'][k:k + 1].to(DEV), return_dict=True)
        S['VC'][k] = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    return S['VC'][k]
@torch.no_grad()
def fwd(S, a, b, cache, ks=()):
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    if m.any(): e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b], past_key_values=cache, use_cache=True).past_key_values
def maxpos(S, k): return int(S['pos'][:, :, :S['spans'][k][1]].max())
```

### B.2 Query sampling used for the later-use score

`experiments/memory_splice/memc3.py` lines 61–67 (blob `e423288d0363`, file md5 `3307da6ec41f18c09202e023ac95370f`):

```python
def queries(H, li, pos_ids, n=64):
    """q for n random tokens of the current chunk at full-attention layer li (post q_norm and RoPE)."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]; sel = torch.randperm(L, device=DEV)[:n]
    q, _ = torch.chunk(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = _rope(q, q, cos, sin)
    return q
```

### B.3 Prompt text, frame size, frame decoding, chat template (thinking off), vision features, cache helpers, question suffix, letter score

`experiments/ovo_bench/m38lib.py` lines 9–60 (blob `cc1bc43b0314`, file md5 `63fce2c1f740b9765d201f73ff85686f`):

```python
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
QALL = {x['id']: x for x in map(json.loads, open(f'{B}/data/lvb_full_stream.jsonl'))}
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']; NL = len(LT)
TXT0 = 'The following is a video stream, shown in time order.'
ALLID = sorted({i for L in 'ABCD' for i in LET[L]}); LPOS = [[ALLID.index(i) for i in LET[L]] for L in 'ABCD']
def nvis(t): return max(1, int(math.floor(float(t) + 0.5 + 1e-6)))   # align 'end', as ovo-03 full KV
def qtext(x): return x['question'] + '\n' + '\n'.join(f'{"ABCD"[i]}. {o}' for i, o in enumerate(x['options']))
def dims(w, h, lo=98, hi=112):
    best = None
    for hh in range(1, 64):
        for ww in range(1, 64):
            if lo <= hh * ww <= hi:
                key = (abs(math.log((ww / hh) / (w / h))), -hh * ww)
                if best is None or key < best[0]: best = (key, hh, ww)
    return best[2] * 32, best[1] * 32
class Vid:
    """decoded frames of one video at mainstream size; frames(ks) -> (2*len(ks), H, W, 3)"""
    def __init__(self, v, all_frames=False, wh=None):
        x0 = next(x for x in QALL.values() if x['video_rel'] == v); self.v = v; self.x0 = x0
        self.W, self.H = wh if wh is not None else dims(x0['w'], x0['h']); self.vr = VideoReader(x0['video'], ctx=dcpu(0), width=self.W, height=self.H)
        self.fps = self.vr.get_avg_fps(); self.n = len(self.vr)
        self.nC = max(nvis(x['realtime']) for x in QALL.values() if x['video_rel'] == v); self.arr = None
        if all_frames: self.arr = self._get(list(range(self.nC)))
    def _get(self, ks):
        idx = [min(self.n - 1, int(round((k + d) * self.fps))) for k in ks for d in (0.0, 0.5)]
        return np.concatenate([self.vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
    def frames(self, ks):
        if self.arr is not None: return np.concatenate([self.arr[2 * k:2 * k + 2] for k in ks], 0)
        return self._get(ks)
def build_inp(frames, ks, nC):
    """input for chunks ks (absolute chunk indices, timestamps k+0.25 s); frames = (2*len(ks), H, W, 3)."""
    content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * len(ks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in ks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(frames[2 * j:2 * j + 2]) for j in range(len(ks))], video_metadata=metas, do_sample_frames=False,
                    size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(ks), T=2 * len(ks), ks=list(ks))
def build(frames, ks, nC):
    Bc = build_inp(frames, ks, nC); S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
def qprefix():
    content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); return pre, post
def visb(S, ks):
    need = [k for k in ks if k not in S['VC']]
    if not need: return
    with torch.no_grad():
        vo = model.model.get_video_features(S['pv'][S['offs'][need[0]]:S['offs'][need[-1] + 1]].to(DEV), S['grid'][need[0]:need[-1] + 1].to(DEV), return_dict=True)
    po = list(vo.pooler_output); assert len(po) == len(need), (len(po), len(need))
    for k, t in zip(need, po): S['VC'][k] = t.to(torch.bfloat16)
```

`experiments/ovo_bench/m38lib.py` lines 81–86 (blob `cc1bc43b0314`, file md5 `63fce2c1f740b9765d201f73ff85686f`):

```python
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v
```

`experiments/ovo_bench/m38lib.py` lines 107–111 (blob `cc1bc43b0314`, file md5 `63fce2c1f740b9765d201f73ff85686f`):

```python
def suffix(x, post):
    return torch.tensor(proc.tokenizer.encode('\n' + qtext(x) + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
def lscore(hn):   # hn: (..., d) bf16 after final norm -> (..., 4) letter scores, as memc.answer
    g = model.lm_head(hn).float()[..., ALLID]
    return torch.stack([torch.logsumexp(g[..., p], -1) for p in LPOS], -1)
```

### B.4 Answer-pass attention patch and question prefix/suffix split

`experiments/ovo_bench/m78lib.py` lines 9–21 (blob `75f96714919a`, file md5 `25731dda693729e57f75e06daf3d78d8`):

```python
HL = [11, 15, 19, 23, 27]; KMAX = 32
BST = {'on': False, 'calls': 0}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn78(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))[None, None]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn78
pre_q, post_q = qprefix()
INSTR = "\nAnswer with the option's letter from the given choices directly."
```

### B.5 Recent window and budget constants, vision batching, full KV (block = 48), attention for scoring, question pass

`experiments/ovo_bench/m90lib.py` lines 12–13 (blob `27386c56b15a`, file md5 `9bc3581e4cbbbb045944790c31c709f6`):

```python
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'; MS = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/memory_splice'
VID = f'{MS}/data/nextqa/NExTVideo'; NL8 = len(FULL); FAC = [2] * 4 + [0] * 4; WN = 1024; MBUD = 8192; EMB = model.get_input_embeddings()
```

`experiments/ovo_bench/m90lib.py` lines 39–59 (blob `27386c56b15a`, file md5 `9bc3581e4cbbbb045944790c31c709f6`):

```python
def vision_all(S, block=48):
    nC = len(S['spans']); VCc = {}
    for i0 in range(0, nC, block):
        ks = list(range(i0, min(i0 + block, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    return VCc
@torch.no_grad()
def full_encode(S, VCc, block=48):
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; n = len(sp)
    for i in range(0, n, block):
        ks = list(range(i, min(i + block, n)))
        for k in ks: S['VC'][k] = VCc[k].to(DEV)
        cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache
# ---------------- B1 stream with carved segment budget
NKVH = {'n': None}
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
```

`experiments/ovo_bench/m90lib.py` lines 180–214 (blob `27386c56b15a`, file md5 `9bc3581e4cbbbb045944790c31c709f6`):

```python
TRN = {'on': False, 'bias': {}, 'calls': 0}
_att_prev = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn90(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (TRN['on'] and li in FULL): return _att_prev(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(j > nc + i, float('-inf'))
    bz = TRN['bias'].get(li)
    if bz is not None:
        nb = bz.shape[0]; m = torch.cat([m[:, :nc - nb], m[:, nc - nb:nc] + bz.float()[None], m[:, nc:]], 1)
    TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    if torch.is_grad_enabled():      # explicit attention (SDPA mem-efficient backward fails with a float mask here); GQA without repeating K/V
        Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
        s = torch.matmul(query[0].view(Hk, rep, nq, d), key[0][:, None].transpose(-1, -2)).float() * sc_ + m
        p = torch.softmax(s, -1); del s
        o = torch.matmul(p.to(value.dtype), value[0][:, None]).reshape(1, Hq, nq, d)
        return o.transpose(1, 2).contiguous(), None
    return m78lib._sdpa(module, query, key, value, m.to(query.dtype)[None, None], dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn90
def qpass(cache, mp, sid, E=None, BZ=None, lens=True, scorer=None):
    """answer pass with grad enabled by the caller; cache (stream snapshot) restored. Returns 5 letter scores and the block outputs of the
    8 full-attention layers (hidden_states[li+1]) at all suffix tokens."""
    st = lin_states(cache); orig = kv_of(cache)
    if E is not None:
        set_kv(cache, {li: (torch.cat([orig[li][0], E[li][0]], 2), torch.cat([orig[li][1], E[li][1]], 2)) for li in FULL}); TRN['bias'] = dict(BZ)
    TRN['on'] = True; TRN['calls'] = 0
    try:
        L = len(sid); e = EMB(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=lens)
        assert TRN['calls'] == NL8, TRN['calls']
        lg = (scorer or lscore5)(out.last_hidden_state[0, -1]); H = torch.stack([out.hidden_states[li + 1][0] for li in FULL]) if lens else None
    finally:
        TRN['on'] = False; TRN['bias'] = {}; set_kv(cache, orig); set_lin(cache, st)
    return lg, H
```

### B.6 B1-like detail store: per-layer factors, per-(layer, KV head) later-use score, selection / eviction, budget check

`experiments/ovo_bench/m100lib.py` lines 1–67 (blob `ec947ee0f0c4`, file md5 `28083706d80cd5ac3d0abf8af842c7ba`):

```python
"""ovo-100 shared code: m90lib on any Qwen3.5 size (MEMC_MODEL env picks the checkpoint; memc reads it).
FACL = per full-attention-layer store factor (env M100_FAC, ':'-separated): 2 = long detail store with twice the per-layer budget,
1 = per-head store at the normal per-layer budget, 0 = prefix + recent window only. Default = the B1 analogue (first half 2, rest 0).
stream100 = m90lib.stream90 generalised to any FACL: per layer capacity = max(0, min(f * base, vcnt_f) - carve) with carve =
NL * ns / (#store layers) (segment entries are carved from the store layers only, equal bytes), and the per-chunk budget check against
the base stream of the same FACL (sum over layers of P + recent + min(f * base, vcnt_f))."""
import os
from m90lib import *
import m90lib
NL = len(FULL); HID = model.config.text_config.hidden_size
_f = os.environ.get('M100_FAC', '')
FACL = [int(x) for x in _f.split(':')] if _f else [2] * (NL // 2) + [0] * (NL - NL // 2)
assert len(FACL) == NL, (FACL, NL)
NSTORE = sum(1 for f in FACL if f > 0)
@torch.no_grad()
def stream100(S, seed, VCc, nsched, nsec, hook=None, track=None, facl=None):
    FACL_ = facl or FACL; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        if hook is not None: hook(k, cache)
        btot = sum(P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_); tot += NL * ns
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
        if track is not None: track.append((dict(vc), [int(otok[j].shape[1]) for j in range(NL)], tot, btot))
    for j in range(NL): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]
    return cache, lay, st
```

### B.7 Entry script (full file): video split, reads, CONF['b1'], output rows

`experiments/ovo_bench/m100a.py` lines 1–50 (blob `b3a527c770ff`, file md5 `60aa8028c818458782a46e645621ad2b`):

```python
"""ovo-100 stage 1 on LVBench (ovo-51's 20 videos / 314 q), Qwen3.5-2B (MEMC_MODEL), no segments, no training.
Stream settings as 9B: 2 fps, 1-s chunks, 8,192 entries per full-attention layer including the 1,024 recent window.
Reads (question at the stream end position): full = all KV; perhead = per-head retention in all 6 full-attention layers (factor 1);
b1 = long store only in the first 3 full-attention layers (factor 2, budget moved there), layers 4-6 keep prefix + recent window;
qonly = prompt prefix only."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r100/s1lvb'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted(VALL, key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
CONF = {'perhead': [1] * NL, 'b1': [2] * (NL // 2) + [0] * (NL - NL // 2)}
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, lens=False, scorer=lscore)[0]]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); tim = {}
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); SID = {i: suffix(QALL[i], post_q) for i in qs}; LG = {i: {} for i in qs}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None)
        for i in qs: LG[i]['qonly'] = rd(c0, mp, SID[i])
        del c0
        t1 = time.time(); cf = full_encode(S, VCc); tim['full'] = round(time.time() - t1, 1); NF = cf.layers[FULL[0]].keys.shape[2]
        for i in qs: LG[i]['full'] = rd(cf, mp, SID[i])
        del cf; torch.cuda.empty_cache(); info = {}
        for nm, fl in CONF.items():
            nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]
            t1 = time.time(); cache, lay, st = stream100(S, int(SIDX[v]), VCc, nsched, [0] * nC, facl=fl); tim[nm] = round(time.time() - t1, 1)
            for i in qs: LG[i][nm] = rd(cache, mp, SID[i])
            info[nm] = dict(lay=lay, budget=st, entries=[int(cache.layers[li].keys.shape[2]) for li in FULL]); del cache; torch.cuda.empty_cache()
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, full_tokens=NF, sec=tim, info=info, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0), smoke=args.smoke)
    with open(f'{OD}/{v}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{v}.jsonl.tmp', f'{OD}/{v}.jsonl')
    right = {k: sum(int(np.argmax(r['lg'][k])) == r['gt'] for r in rows) for k in rows[0]['lg']}
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'GB', vrow['gb_peak'], 'right', right, 'entries', {k: x['entries'] for k, x in info.items()}, 'budget', {k: x['budget'] for k, x in info.items()}, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('model', os.environ.get('MEMC_MODEL'), 'full layers', FULL, 'part', args.part, 'videos', vids, flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{v}.jsonl'): one(v)
if not args.smoke: open(f'{OD}/.part{args.part}', 'w').write('done')
print('ALL_DONE', flush=True)
```

