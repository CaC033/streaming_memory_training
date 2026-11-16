# T002 — Stage-1 projector on all 378 Vript training streams (ovo-125 B2 recipe, both loss weights 1)

| field | value |
|---|---|
| status | ready |
| owner | |
| deadline | GPU access ends 2026-11-18. Send back whatever checkpoints exist by then, even if training has not finished. |
| code | [`T002_code/`](T002_code/): stand-alone, no project imports; see [`T002_code/README.md`](T002_code/README.md) |
| data on Google Drive | folder `streaming_memory_T002_vript_stage1/`: https://drive.google.com/drive/folders/1jIg07n6180mmVWxKSxIdj2gaFfXfV_NY?usp=sharing (anyone with the link can edit) |
| estimated runtime | about 10–12 h on one GPU (L40S figures below); less if encoding runs on several GPUs |

## Goal

Train the stage-1 projector, and only the projector, on all 378 Vript training streams. That is 29,054 segments of 30 s; after the
filters below, about 28.9k segments go into training. The projector maps one WeMM-Embedding-2B vector of a 30-s segment (2048-d) through
`Proj100` to 8 soft tokens. Frozen Qwen3.5-2B reads them as 10 K/V entries. The objective is the one in ovo-125 B2, with one change: both loss
weights are 1.

```
loss = description cross-entropy (mean over the 16 segments of a batch)
     + 1.0 × KL(teacher ‖ student), summed over the ranked segments of the batch / 16
teacher = softmax(WeMM text-cosine of 16 candidate sentences / tau_t)
student = softmax((Qwen per-token mean log-lik of the sentence with the segment's entries − without) / tau_s), tau_s learnable
```

`train.py` uses `--lam 1.0` by default, so there is no flag to change. ovo-125 B2 used 1.8.

The earlier run (ovo-125 B2) trained on 11,568 segments from 150 streams, about 40% of the data. This task uses all of it, about 2.5× as much.

## What is already done (do not redo)

- **WeMM vectors of 13,231 segments:** 155 training streams (11,949 segments) and all 17 validation streams (1,282 segments). They are on Drive in
  `features/tiles/<stream>.npz` (172 files, 55 MB). Each file holds `tile` (n × 2048, float16), `tiles` (start/end second) and `kend`.
- **Streams, targets, splits:** `data/streams.json` on Drive (103 MB, md5 `f66a7ae73a22d81abbdfc3041fa3e943`). It holds 378 train and 17 val
  streams. Each stream joins four ~10-min excerpts from four different videos. It also holds the 30-s segment table and each segment's
  description target.
- **Source video list:** the 223 training streams without vectors need 485 source videos (`T002_code/videos_needed.txt` / `.json`, 106.8 GB raw).
  308 of these videos also have excerpts in already-encoded streams. Only the missing streams are encoded. The videos are not on Drive.
  `fetch_videos.py` downloads them from the public Hugging Face dataset `Mutonix/Vript`.

## Setup: what to download from where

There are three sources:

| what | from | size |
|---|---|---|
| 172 existing WeMM segment files + `streams.json` | Google Drive, folder `streaming_memory_T002_vript_stage1/` (https://drive.google.com/drive/folders/1jIg07n6180mmVWxKSxIdj2gaFfXfV_NY?usp=sharing) | 160 MB |
| 485 Vript source videos | Hugging Face dataset https://huggingface.co/datasets/Mutonix/Vript (public), fetched by `fetch_videos.py` | 106.8 GB |
| two models | Hugging Face https://huggingface.co/Qwen/Qwen3.5-2B and https://huggingface.co/tencent/WeMM-Embedding-2B | about 10 GB |

```
# 0. code
git clone https://github.com/RenaGao/streaming_memory_training.git && cd streaming_memory_training/tasks/T002_code
pip install -r requirements.txt          # same versions where possible: torch 2.10 (cu128), transformers 5.5.4, flash-attn 2.8.3,
                                         # flash-linear-attention 0.5.2, triton 3.6.0, qwen-vl-utils 0.0.14, decord 0.6.0

# 1. paths (choose your own)
export T002_DATA=/path/t002_data T002_OUT=/path/t002_out QWEN_PATH=/path/models/Qwen3.5-2B WEMM_PATH=/path/models/WeMM-Embedding-2B

# 2. models
hf download Qwen/Qwen3.5-2B --local-dir $QWEN_PATH
hf download tencent/WeMM-Embedding-2B --local-dir $WEMM_PATH

# 3. Drive data. Easiest: open the link in a browser and download the folder (Drive zips it), then put it in this layout:
#    Drive features/tiles/*.npz  ->  $T002_DATA/tiles/*.npz
#    Drive data/streams.json     ->  $T002_DATA/streams.json
#    Or with rclone (any Google Drive remote "gd" of your account; the folder id comes from the link):
#    rclone copy gd:features/tiles $T002_DATA/tiles --drive-root-folder-id 1jIg07n6180mmVWxKSxIdj2gaFfXfV_NY
#    rclone copyto gd:data/streams.json $T002_DATA/streams.json --drive-root-folder-id 1jIg07n6180mmVWxKSxIdj2gaFfXfV_NY
#    (gdown --folder stops at 50 files per folder; tiles/ has 172, so do not use gdown for it.)
ls $T002_DATA/tiles | wc -l               # must print 172
md5sum $T002_DATA/streams.json            # must print f66a7ae73a22d81abbdfc3041fa3e943

# 4. Vript videos from Hugging Face. Only the 485 listed in videos_needed.json are fetched, by HTTP range reads from the
#    dataset's zip files, not the whole dataset. Set HF_TOKEN only if HF asks for login.
#    File names: videos_needed.txt lists the 485 files (<video id>.mp4). On HF, Vript stores each long video as one member of
#    vript_long_videos/video_<zip>_of_1095.zip; videos_needed.json gives per video its zip number, member name and byte size
#    (e.g. --M1auvYQJA.mp4 is in vript_long_videos/video_571_of_1095.zip, 213,520,931 bytes). 396 zips are involved.
python fetch_videos.py --dry_run          # prints 485 videos / 396 zips / 106.8 GB and checks the first zip; downloads nothing
for p in 0 1 2 3 4 5; do python fetch_videos.py --part $p --nparts 6 & done; wait      # -> $T002_DATA/raw/<video>.mp4
```

After step 4, run the steps below from step 1 (transcode). Step 0 in the table below is the download just done.

## Steps

The commands are in `T002_code/README.md`. The slurm files are examples. Without slurm, run the same script directly, e.g.
`python train.py --name stage1` or `python encode_segments.py --part 0 --nparts 1`.

| # | step | script | measured on Spartan (L40S) | full data |
|---|---|---|---|---|
| 0 | download 485 videos from HF | `fetch_videos.py` (6 parallel parts) | 12–14 MB/s per worker | 106.8 GB, about 25–30 min |
| 1 | transcode: 2 fps, short side 448, never upscaled | `transcode.py` | 17.7-min video in 12.3 s with 4 threads | about 20 min with 8 workers |
| 2 | WeMM vectors of the missing streams | `encode_segments.py` (only streams without a tile file) | 1.04 s per segment | 17,105 segments, about 4.9 GPU-h |
| 3 | training segments + sentences | `prep.py` (CPU; asserts all 378 streams have tiles) | < 1 min for 151 streams | a few min |
| 4 | WeMM text embedding of the sentences | `text_embed.py` (2 parts) | 18,412 sentences in 29 s | 2–3 min per part |
| 5 | Qwen log-likelihood without segment | `none_ll.py` | 36,823 sentences in 84 s | 3–4 min |
| 6 | 16 candidates per segment + teacher | `cands.py` (CPU; prints tau_t) | 77 s for 11,647 segments | 5–10 min |
| 7 | training | `train.py --name stage1` | 2.05 s per update, 21.8 GB peak | about 7,225 updates (4 passes), about 4.3 h |

Training settings, all defaults of `train.py` and identical to B2:

- `Proj100` from scratch with seed 104. Qwen is frozen. No LoRA.
- Optimiser: AdamW, lr 3e-4, weight decay 0.01. Warm-up 20 updates, then cosine decay to 0.1× of the peak.
- Gradient clipping 1.0, dropout 0.1.
- Batch: 16 segments, 16 candidate sentences each, `--chunk 4`.
- tau_s is learnable. It starts at 0.25 and has its own lr of 3e-3.
- Data order: one shuffle with seed 104, repeated for 4 passes (`--epochs 4`).
- tau_t is fitted by the B2 rule: the median teacher top-1 probability over training segments equals 0.5. B2 got 0.0614; the value will
  differ slightly on the full data.

## Outputs to send back

Upload these into a new folder `returns/` inside the same Drive folder (https://drive.google.com/drive/folders/1jIg07n6180mmVWxKSxIdj2gaFfXfV_NY?usp=sharing):

1. `$T002_OUT/stage1/`:
   - every `val_step<N>.pt` (saved every 250 updates, never overwritten)
   - `final.pt`, `state.pt`
   - `log.jsonl` (one line per update)
   - `val.jsonl` (the 400-group validation check every 500 updates, on the 17 validation streams)
2. The 223 new `tiles/<stream>.npz`. We reuse them for evaluation.
3. `$T002_OUT/prep/cands.json` (holds tau_t) and the logs of all steps (`logs/`).

The checkpoint format is the flat `Proj100` state dict plus `VIS_RMS`, which our evaluation code loads with `load_proj100`.
If time runs out, `state.pt` and the latest `val_step<N>.pt` are enough. Resubmitting the same command resumes from `state.pt`.

## If time is short

- Encoding is the long step before training. Run its 16 parts on as many GPUs as are available.
- If some streams are still unencoded on the last day, run `python prep.py --allow_missing` and train on what exists. Write down how many
  streams and segments were used. `prep.py` prints both.

## How much the code was checked (Spartan, 2026-11-16, jobs 35226067 and 35226369, L40S)

Full table: `T002_code/t002_check_table.md`.

**Bitwise identical to the project code within one job:**
- description CE per row, rank deltas, KL
- the full projector gradient of one update (37.8M values, cos 1.0), with both a trained and a fresh projector
- the no-segment log-likelihood of all 36,823 sentences
- the 400-group validation check with the B2 weights: ce_own 2.1225, ce_other 2.4708, own < other in 400 groups
- the first 12 logged updates of `train.py`, which equal the B2 log

**Identical on CPU:** `prep.py` and `cands.py` reproduce B2's segment list, sentences, candidate sets and tau_t.

**Checked less completely:**
- `encode_segments.py` was compared only with a stored tile (stream v0125, 69 segments, cosine ≥ 0.99991). The original encoder was not rerun
  in the same job.
- WeMM text embedding was checked on half of the sentences (18,412), bitwise identical.
- Transcoding was checked on one video (3PMwvq6VTjU): same md5 as our file.
- Download was tested on that one video plus a dry run (485 videos, 396 zips, all listed).

Across jobs and GPUs, the code is not bitwise deterministic. The project code itself drifts by up to 0.056 nats in no-segment log-likelihood and
0.01 in the 400-group check. A rerun therefore matches B2 only at this level.

Other differences from B2:
- Hard-negative neighbour segments are drawn from all other videos, since every segment is now a training segment.
- `state.pt` also stores the RNG states, so a resumed run continues exactly.

Not tested: H100. The code uses fla Triton kernels with backward. On Spartan an earlier fla backprop job failed on H100 because of the Triton
version. If it fails there, use A100/L40S/L4, or match `triton==3.6.0`.

## Optional 2-minute environment check (after step 1, before step 2)

Encode one already-delivered stream into a scratch directory and compare it with the Drive file. All four source videos of v0125 are in the
download list. Cosine per segment should be ≥ 0.999:

```
python encode_segments.py --streams v0125 --out /tmp/t002chk
```

Then compare `/tmp/t002chk/v0125.npz` `tile` with `$T002_DATA/tiles/v0125.npz` `tile`.
