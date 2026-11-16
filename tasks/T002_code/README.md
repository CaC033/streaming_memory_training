# t002: stand-alone stage-1 projector training (ovo-125 "B2" recipe) for all 378 Vript training streams

A WeMM-Embedding-2B 30-s segment vector goes through `Proj100` and becomes 8 soft tokens. Frozen Qwen3.5-2B reads them as 10 K/V entries
(`<|vision_start|>` + 8 soft + `<|vision_end|>`), written at slot 0 from the prompt-prefix state. Training uses two losses: description
cross-entropy, plus `lam` x KL(WeMM text-cosine teacher || Qwen student) over 16 candidate sentences per segment. Only the projector is
trained (no LoRA). The code is copied verbatim from the project scripts (see each file's header); only paths and imports changed. On Spartan
it computes the same numbers as the project code, bit for bit (check table: t002_check_table.md).

## Environment variables
| variable | meaning |
|---|---|
| `QWEN_PATH` | local copy of `Qwen/Qwen3.5-2B` |
| `WEMM_PATH` | local copy of `tencent/WeMM-Embedding-2B` (loaded with `trust_remote_code=True`) |
| `T002_DATA` | data root: `streams.json`, `tiles/<stream>.npz` (172 delivered on Drive; 223 more made by step 2), `raw/` + `videos/v2/<video>.mp4` (steps 0-1) |
| `T002_OUT` | output root: `prep/` (steps 3-6) and `<run name>/` (step 7) |
| `PYBIN` | python executable for the slurm examples (default `python`) |
| `HF_TOKEN` | optional, only if Hugging Face asks for authentication in step 0 |

Install the packages listed in requirements.txt (the GPU steps need flash-attn and flash-linear-attention/Triton).

## Steps (run from this directory)
```
# 0. Vript source videos for the 223 training streams without tiles: 485 videos, 106.8 GB, 217 h (videos_needed.json / .txt)
python fetch_videos.py --dry_run                              # plan + reachability check, downloads nothing
for p in 0 1 2 3 4 5; do python fetch_videos.py --part $p --nparts 6 & done; wait      # -> $T002_DATA/raw/<vid>.mp4
# 1. 2-fps transcodes, short side 448 (can run while step 0 is still downloading; it waits for files)
python transcode.py --workers 8 --threads 4                   # -> $T002_DATA/videos/v2/<vid>.mp4 ; raw/ can be deleted afterwards
# 2. WeMM 30-s segment vectors of every stream whose tile file is missing (GPU)
sbatch --array=0-15 slurm_encode.sh                           # -> $T002_DATA/tiles/<stream>.npz
# 3. training segments + sentences (CPU; asserts that all 378 training streams have tiles)
python prep.py                                                # -> $T002_OUT/prep/segs.json, sents.json
# 4. WeMM text embedding of every sentence (GPU)
sbatch --time=00:20:00 --export=ALL,SCRIPT=text_embed.py,ARGS="--part 0 --nparts 2" slurm_gpu.sh
sbatch --time=00:20:00 --export=ALL,SCRIPT=text_embed.py,ARGS="--part 1 --nparts 2" slurm_gpu.sh
# 5. no-segment log-likelihood of every sentence (GPU)
sbatch --time=00:20:00 --export=ALL,SCRIPT=none_ll.py slurm_gpu.sh                    # -> prep/none_ll.npy
# 6. candidate sets + teacher (CPU, after step 4)
python cands.py                                               # -> prep/cands.npz, cands.json (tau_t printed)
# 7. training (GPU; both loss weights 1 by default = --lam 1.0; B2 used --lam 1.8)
sbatch --time=08:00:00 --export=ALL,SCRIPT=train.py,ARGS="--name stage1" slurm_gpu.sh  # resubmit the same command to resume
```
Outputs of step 7 in `$T002_OUT/stage1/`:
- `val_step<N>.pt` every 250 updates (never overwritten), `final.pt` and `state.pt`. Each `.pt` is a flat projector state dict plus `VIS_RMS`,
  the format that `m100lib.load_proj100` / `t002lib.load_proj100` read.
- `log.jsonl`, one line per update.
- `val.jsonl`: the 400-group validation check every 500 updates (also kept in `eval/`).

## Files
See the header docstring of each file. The data files are `vmt_option_sentences.json` (3,103 VideoMarathon option statements),
`videos_needed.json` / `videos_needed.txt` (485 source videos with their zip index, member and size) and `vis_rms.json` (projector output scale).

## Expected runtime (measured on Spartan, NVIDIA L40S; job 35226067)
| step | measured | full data (about 28.9k training segments) |
|---|---|---|
| 0 download | ovo-104: 6 parallel workers at about 12-14 MB/s each | 106.8 GB, about 25-30 min with 6 workers |
| 1 transcode | 17.7-min video in 12.3 s (4 threads) | 217 h of video, about 2.5 h for one 4-thread worker, about 20 min for 8 workers (32 cores) |
| 2 encode | 1.04 s per 30-s segment (69 segments in 71.8 s) | 17,105 segments, about 4.9 GPU-h + about 1 min model load per array task (16 tasks: about 20 min each) |
| 3 prep | under 1 min for 151 streams | a few min (CPU) |
| 4 text_embed | 18,412 sentences in 28.9 s | about 87k sentences, about 2-3 min per part |
| 5 none_ll | 36,823 sentences in 84 s | about 3-4 min |
| 6 cands | 77 s for 11,647 segments | about 5-10 min (CPU; the neighbour search grows with N^2) |
| 7 train | 2.05 s per update (batch 16, 16 candidate sentences per segment, chunk 4), 21.8 GB peak | ceil(28.9k x 4 / 16) = about 7,225 updates, about 4.1 h, + 14 checks of 400 groups (about 45 s each), about 4.3 h in total |
