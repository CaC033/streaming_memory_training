# HANDOFF — streaming long-video memory (InteractionMEM-TTT)

> 2026-11-21: for the scripts behind each table of the current ACL draft (full LVBench, Video-MME, OVO-Bench; ovo-145 to ovo-154) see [`PAPER_CODE_MAP.md`](PAPER_CODE_MAP.md). The code map below covers the earlier experiments.

Entry point for a new agent or collaborator. Written 2026-11-13, at commit time of ovo-111 (running). Read this file, then
[`AGENTS.md`](../AGENTS.md) (binding working rules), then only the report you need. Every number below is copied from the file
named next to it; paths are relative to `experiments/ovo_bench/` unless they start with `experiments/`, `docs/` or `$`.

Note on the records: `experiments/STATE.md`, `experiments/SYNTHESIS.md`, `experiments/closed.md` and `experiments/DESIGN.md`
were last rewritten on 2026-11-05 and describe the **Qwen3.5-9B** line (ovo-01..84). The current line (ovo-100 onwards) is on
**Qwen3.5-2B** and is described only here, in `experiments/ledger.csv` and in the reports. This file is the current state.

---------------------------------------------------------------------------------------------------------------------------

## a. Goal and current question

We build a **bounded, online, streaming memory** for long-video question answering on a **frozen Qwen3.5-2B**. Frames are seen
once, in order, at 2 fps; what is stored is decided before any question arrives; storage per full-attention layer is fixed and does
not grow with video length. Storage has two parts: a **detail store** (real visual KV entries kept by a later-use score) and a
**segment path** (one WeMM-Embedding-2B vector per 30 s, turned into a few soft tokens whose KV entries are kept in a small
section). It is a method paper: the target is to beat the bounded base without the segment path, at the same bytes, and the
segment path must help **because of the content of this video** (own-video segments must beat another video's segments placed in
the same slots).

**Current research question:** the stored segment entries carry answer information (ovo-108), but Qwen does not read them by
content (ovo-109: attention follows position; ovo-107/110: own == other). ovo-111 trains a gated, separate read of the segment
section so that Qwen reads the segment content and own-video segments beat other-video segments, in particular when the detail
store has lost the evidence.

## b. Current system, mechanically

- **Backbone**: Qwen3.5-2B, frozen (`$MODELS_DIR/Qwen3.5-2B`). 24 layers; full attention at layers 3/7/11/15/19/23 (6 layers,
  8 query heads, 2 KV heads × head_dim 256); the other 18 layers are Gated DeltaNet with a fixed-size recurrent state
  (`config.json`: `num_hidden_layers` 24, `num_attention_heads` 8, `num_key_value_heads` 2, `head_dim` 256, `full_attention_interval` 4).
- **Input**: 2 fps, 1-s chunks (2 frames per chunk), streamed chunk by chunk (`m38lib.py` `Vid`/`build_inp`).
- **Budget**: 8,192 entries per full-attention layer including a recent window of about 1,024 entries (984 in the ovo-111 runs,
  `results/r111/an111z_stage0_out.md`). Experiments also use 2,048 and 4,096 to simulate longer videos.
- **Detail store ("B1-like base")**: per (layer, KV head) retention by later-use score; only the first 3 full-attention layers
  (3/7/11) keep old entries, with twice the per-layer budget; layers 15/19/23 keep only prompt prefix + recent window
  (`m100lib.py`: `FACL` default = first half 2, rest 0). Example at budget 8,192 with a 350-entry section: detail entries per
  layer [13688, 13688, 13688, 0, 0, 0], recent window 984 (`results/r111/an111z_stage0_out.md`).
- **Segment path**: 30-s tiles of the stream → WeMM-Embedding-2B (2048-d vector per tile, `m111w.py`, `m104w.py`) → projector
  `Proj100` (m = 8 soft tokens) → at the end of each 30-s segment, a **side forward from the current full stream state** writes
  `<|vision_start|>` + 8 soft tokens + `<|vision_end|>` = 10 entries per full-attention layer; these entries are **cut out of the
  stream cache right away** (the stream itself is bitwise unchanged) and kept in the segment section (`m104e.py`, `m104one.py`).
  The section has 512 entries per layer (about 51 groups of 10) carved out of the same per-layer budget (equal bytes). When full,
  the adjacent pair of groups with the smallest summed segment count is merged by count-weighted averaging of their KV
  (`m104lib.py` docstring; `m104e.py`). ovo-111 streams have ≤ 51 segments, so nothing is merged there.
- **ovo-110 add-on**: key/value LoRA (rank 16, alpha 16) on `k_proj`/`v_proj` of the 6 full-attention layers, active **only**
  while a segment's 10 tokens are written; B = 0 at start, so step 0 equals ovo-107 bitwise (`m110lora.py`).
- **ovo-111 add-on (gated read)**: in each full-attention layer, for every query of the question pass, output =
  path 1 (the existing attention over prompt prefix + detail store + recent window + own tokens, section columns cut out) +
  `g[layer, query head]` × path 2 (a separate softmax over the section entries only, explicit fp32). `g` is 6 × 8, zero at
  start, so g = 0 gives bitwise the base output (`m111g.py`). This replaces reading the section in the same softmax as the detail
  store (LLaMA-Adapter-style zero-init gate; Memorizing-Transformers-style separate memory softmax).
- Architecture figure (paper repo, not this repo): GitHub `RenaGao/-ACL-2027-memory-light-training`,
  `latex/figures/architecture.pdf` (draft rewritten for the 2B system at commit `1ecb625`).

## c. Experiment timeline ovo-85 .. ovo-111

Source for every row: `experiments/ledger.csv` (columns `main_result`, `control_other`, `verdict`) unless stated. "LVBench 314"
= the 20 LVBench videos of ovo-51 (`data/qsel51.json`), all 314 of their questions. Counts are questions answered right.
Brackets = 95% bootstrap interval over videos (or streams). Reports are under `experiments/ovo_bench/reports/`.

**Qwen3.5-9B segment line (ovo-85..99)**

| id | question | key result | report |
|---|---|---|---|
| ovo-85 | Can Qwen read WeMM segment content through 8 projector soft tokens (NExT-QA training)? | NExT-QA held-out: distill-only 1,290 vs question-only 792, teacher 1,469; LVBench insertion distill-only 202 vs base 201; soft tokens alone − question only +41 [+24, +58]. mixed | `85_2026-11-06_wemm_soft_token_projector.md` |
| ovo-86 | Write segment soft tokens into the bounded stream | base 199 / own 190 / other 188; own − other +2 [−4, +9]. negative | `86_2026-11-07_segment_tokens_in_stream.md` |
| ovo-87 | Why ovo-86 fails (representation diagnosis) | content retrievable from V (0.94–1.00); inserting segments perturbs later K/V and DeltaNet state regardless of content. diagnostic | `87_2026-11-07_segment_tokens_in_stream_diagnosis.md` |
| ovo-88 | Segment KV written by a side forward, stream untouched | base 196 / own all segments 189; on the 51 questions full-KV-right & bounded-wrong own − other +10 [+5, +16]. mixed | `88_2026-11-07_segment_kv_side_write_selection.md` |
| ovo-89 | Section carved from the detail budget (equal bytes), down-weighted reads | cap 512 + logit −3: 200 vs base 197 (+3 [−5, +10]). mixed | `89_2026-11-07_segment_budget_carveout_reads.md` |
| ovo-90 | Projector trained on long_train streams (teacher hidden states) | LVBench m=8: no read 195 / trained 193 / other 194. negative | `90_2026-11-07_segment_projector_longtrain_pilot.md` |
| ovo-91 | Which write removes content | isolation + rotation write removes content; side forward trained 199 vs other 193 (314 q +6 [+0, +12]). positive (diagnostic) | `91_2026-11-07_segment_content_diagnosis.md` |
| ovo-92 | (no ledger row, no report; `results/r92/tiles` holds WeMM tiles used by ovo-93; ovo-93 notes "接 ovo-91/92") | — | — |
| ovo-93 | Merge rules when the section is full | no read 194; 7 rules 189–193. Merge rule is not the limit. negative | `93_2026-11-07_segment_merge_rules.md` |
| ovo-94 | (no ledger row) zero-GPU analysis set: `analysis_ovo94/` (`answer_in_segment/REPORT.md`, `mechanism_repr/report94_mechanism.md`, `devil/REPORT_devil.md`, `stats_design/REPORT_stats_design.md`) | — | `analysis_ovo94/` |
| ovo-95 | Routing / position / translation diagnostics | evidence-group enrichment 1.07× (uniform 0.099); position is not the cause. diagnostic | `95_2026-11-08_segment_routing_position_translation.md` |
| ovo-96 | Delivery ladder | question only 95; segment directly in prompt 138; K/V only 109; DeltaNet state only 135; side K/V in stream 102–103. Content travels mainly via DeltaNet state. diagnostic | `96_2026-11-08_segment_delivery_ladder.md` |
| ovo-97 | Projector retrained for the K/V-only read | LVBench K/V-only new 134 vs old 110 (+24 [+7, +43]); own − other +44 [+28, +61]. positive | `97_2026-11-08_projector_trained_for_kv_only.md` |
| ovo-98 | ovo-97 projector back in the real stream | no read 199, new projector all segments 184 (−15 [−30, +0]). Gain vanishes at the in-stream write. negative | `98_2026-11-08_kv_trained_projector_in_stream.md` |
| ovo-99 | Projector trained inside the system (writes with grad) | LVBench no read 199 / new 192 / other 194. Segments harmless, not useful. negative | `99_2026-11-09_projector_trained_in_system.md` |

**Qwen3.5-2B line (ovo-100..111)**

| id | question | key result | report |
|---|---|---|---|
| ovo-100 | Rebuild the base on 2B | LVBench 314: full KV 139, per-head 144, B1-like 162, question only 87; full KV − B1-like −23 [−43, −4]. stop (premise gate not met) | `100_2026-11-09_segment_path_on_2b.md` |
| ovo-101 | 2B headroom without training | evidence clip 1 fps 196 (vs B1-like +34 [+14, +54]); WeMM-2B evidence-overlap tile ranks the right option first 55.4% (other-video tiles 23.0%) | `101_2026-11-10_2b_headroom_checks.md` |
| ovo-102 | Same on 0.8B | full KV 159, B1-like 155, full KV − B1 +4 [−9, +17] | `102_2026-11-10_bounded_vs_full_on_0p8b.md` |
| ovo-103 | Why 2B full KV is worse | 2B: first 3 layers keep all 117, full KV 137, B1-like 160 → interference from keeping all old content in layers 3/7/11 | `103_2026-11-10_why_2b_full_kv_worse.md` |
| ovo-104 | Projector on Vript segment captions (warm-up) | LVBench base 158, read own 114 (−44 [−66, −23]), other 121; detail store masked own 85 vs other 68 (+17 [+1, +32]) | `104_2026-11-11_vript_projector_batch1.md` |
| ovo-105 | Plan A (captions for whole videos) | paused before training (user: caption fine-tuning does not match QA). Only RUNNING.md row; no report | — |
| ovo-106 | Projector trained with VideoMarathon QA, full read | LVBench own 169 vs base 156 (+13 [−7, +32]); other 177 | `106_2026-11-11_vmarathon_qa_projector.md` |
| ovo-107 | QA + own/other contrast on must-see questions | LVBench own 178 vs base 158 (+20 [+2, +38]); other 178 (own − other +0 [−8, +9]); contrast loss stayed 0.67–0.77 (log 2 = 0.693) | `107_2026-11-11_vmarathon_qa_contrast.md` |
| ovo-108 | Does the stored WeMM vector carry the answer? (zero training) | 30-s unmerged best: LVBench known position 58.0% vs other 25.2% (+32.8 [+23.7, +41.5]); unknown position, max over groups 51.3% vs 29.9%; merging to 51 groups about −5 points; question picks 3 groups 37.3% | `108_2026-11-12_wemm_storage_cosine.md` |
| ovo-109 | Does Qwen attend to the right group? | section gets ~30% of attention; evidence group 10.2% vs uniform 9.9% (1.03×); other video same slot 10.1%; own/other group attention correlation 0.906 | `109_2026-11-12_attention_to_groups.md` |
| ovo-110 | Soft-token-only K/V LoRA (+ projector), QA + contrast | **stopped at step 50 by the user.** VideoMarathon val 417 q: own 288 / other 291 / none 289; must-see 218 q: 115 / 115 / 129; masked detail store own 78 vs other 64; contrast loss 0.677–0.791 ≈ log 2 | `110_2026-11-13_softtoken_kv_lora.md` |
| ovo-111 | Gated separate-softmax read of the section + LoRA + projector | **running** (no report yet; design and stage-0 tables below) | `results/r111/an111z_stage0_out.md`, `an111b_out.md`, `an111v_step0.md` |

### ovo-111 design (from `m111t.py`, `m111g.py`, `vmt/*.py` docstrings)

- **Data**: VideoMarathon (HF `jylins/videomarathon`) multiple-choice questions that carry one time range in the stem, on
  ActivityNet, YouCook2 and the 77 Vript (Panda-70M) videos we have. The phrase carrying the time range is **removed** from the
  question (kept only as evidence time); questions with any time left or < 4 words are dropped (`vmt/vmt_build.py`). Multiple
  choice only; videos split 9:1 by video (`vmt/vmt_select.py`).
- **Ambiguity filter**: a question is kept only if the right option's best WeMM cosine over the stream's segments ≥ every wrong
  option's best cosine (`vmt/vmt_streams.py`).
- **Streams**: one per target video: filler videos + target + filler videos, **≤ 51 segments of 30 s**, so the section never
  merges and every evidence segment stays as written; the question time is the end of the stream. `--askall 1`: questions of every
  video in the stream are asked (training file `data/vmt/streams_train_askall.json`, 300 streams, + `streams_train_extra.json`,
  100 streams, `--extra`). Validation: `data/vmt/streams_val2.json` (20 streams picked by `results/r111/val_pick.json`).
- **Training mix**, per stream: detail budget drawn from 2,048 / 4,096 / 8,192; condition `del` (p = 1/2: the evidence span ± 1 s
  of each question's detail-store entries masked per layer and KV head), `mask` (p = 1/4: whole detail store masked), `keep`
  (p = 1/4). One update = 2 streams of similar length; the partner's segment vectors placed in this stream's slots by time
  proportion are the "other" route. Loss = CE of the right letter (own route) + `wc` × softplus(c_other − c_own) on questions that
  a blind test (question only, 3 option orders, right in ≥ 2 of 3 = answerable without video) marks as needing the video.
  Trained: projector (init `results/r107/train_qw/val_step200.pt`), K/V LoRA (B = 0), gate g (lr 1e-2, no weight decay).
  `val_step<N>.pt` every 50 updates incl. step 0; `state.pt` for resume.
- **Cached stream states**: producer jobs (`--mode produce --pos a:b`) run the stream once and save CPU snapshots per training
  pair position to `results/r111/trcache/<target>.pt` + `.ok`; short trainer jobs (`--mode train --cache 1 --cache_from N`) take a
  lock file (`results/r111/train/lock`, heartbeat, stale after 180 s) so only one trainer runs, wait for `.ok` files, and delete
  each cached state after use. Positions before `--cache_from` are streamed live.
- **Stage 0** (no training; 60 old val streams `data/vmt/streams_val.json`, 209 MC questions; start = ovo-104 warm-up projector,
  LoRA B = 0, the **old one-softmax read**; `results/r111/an111z_stage0_out.md`):

  | read | budget 2,048 | budget 8,192 |
  |---|---|---|
  | no segments | 148 | 158 |
  | own segments | 101 | 106 |
  | other-video segments | 94 | 110 |
  | detail store masked, no segments | 127 | 127 |
  | masked + own | 86 | 90 |
  | masked + other | 75 | 75 |
  | question only | 122 | 122 |
  | own − other | +7 [−5, +20] | −4 [−19, +11] |
  | masked: own − other | +11 [−4, +27] | +15 [−1, +32] |
  | own − no segments | −47 [−64, −30] | −52 [−70, −34] |

- **Stage 0b** (same streams; evidence-span detail entries deleted at question time; `results/r111/an111b_out.md`):

  | read | budget 2,048 | budget 8,192 |
  |---|---|---|
  | not deleted, no segments (explicit-attention control) | 152 | 157 |
  | deleted, no segments | 136 | 146 |
  | deleted + own | 99 | 103 |
  | deleted + other | 91 | 107 |
  | deleted − not deleted (no segments) | −16 [−25, −8] | −11 [−19, −4] |
  | after deletion: own − other | +8 [−7, +23] | −4 [−18, +11] |
  | mean entries deleted per question (3 store layers, mean over KV heads) | 94.5 | 1033.3 |

- **Step-0 validation** of the ovo-111 trainer (20 val2 streams, 250 MC; g = 0, B = 0; `results/r111/an111v_step0.md`):
  none = own = other at every budget/condition (2,048 keep 183, del 175; 8,192 keep 192, del 185); all 48 gate values 0.0000.
  This is the bitwise-identity check of the gated read at zero init.
- Progress when this file was written: 37 updates in `results/r111/train/log.jsonl` (status only, not a result).

## d. Settled findings and closed directions

From ledger verdicts and the reports above; user decisions are marked (user). SYNTHESIS/closed.md do not yet contain the 2B line.

- On 2B, the bounded B1-like store beats full KV (162 vs 139, ovo-100); not on 0.8B (+4 [−9, +17], ovo-102). Cause: interference
  from keeping all old content in the first 3 full-attention layers (117 vs 160, ovo-103). Bounded > full is a 2B property.
- 2B has headroom: seeing the evidence adds 34 questions (ovo-101).
- Storage carries content: WeMM 30-s vectors, unmerged, rank the right option far above other-video vectors (ovo-108). Merging to
  51 groups costs about 5 points; the loss when the position is unknown is mainly in picking the group by the question.
- Reading is the bottleneck: the section gets attention but the evidence group is not picked by content (1.03×, attention follows
  position; ovo-109). On 9B too: routing enrichment 1.07× (ovo-95).
- Caption warm-up hurts in the full read (−44, ovo-104); QA training turns that into a general gain (+13, ovo-106) that does not
  depend on own content; contrast adds +9 more but own == other, contrast loss stays at log 2 (ovo-107).
- K/V LoRA alone on data where the no-segment read already answers most must-see questions (129/218) did not make own beat other
  (288 vs 291) → stopped by the user at step 50 (ovo-110). New training data must have headroom (hence evidence deletion in ovo-111).
- Reading the section inside the same softmax as the detail store costs 47–52 questions at start (ovo-111 stage 0) → replaced by
  the zero-init gated separate read (m111g.py), which is bitwise the base at g = 0 (ovo-111 step 0).
- Deleting the evidence-span detail entries costs 11–16 questions with no segments (stage 0b): this is the room the segment path
  must fill.
- 9B line (ovo-85..99, closed): content is readable from soft tokens in isolation (ovo-85, ovo-97) but is lost when written in
  the stream: the isolation + rotation write removes it (ovo-91), content travels mainly through the DeltaNet state (ovo-96), the
  K/V-only projector's gain disappears at the in-stream write (ovo-98), and in-system training made segments harmless, not useful
  (ovo-99). Merge rule was not the limit (ovo-93).
- (user) LVBench is **never** used for training (no LVBench video, including non-evaluation ones), because the full 1,549-q
  evaluation comes later.
- (user) Time phrases are stripped from training questions: the model must not find the segment by a time stamp.
- (user) In training, the evidence segment must be present and unmerged in the section at question time.
- (user) Segment-merge design is postponed until the model reads unmerged segments; the user dislikes averaging as the only merge.
- (user) Whole-segment questions ("main activity", "what happens first") are never dropped by sentence pattern.

## e. How to run (environment-independent)

### e.1 Variables

```bash
export PROJECT_ROOT=/path/to/InteractionMEM-TTT        # this repo; on Spartan /data/gpfs/projects/punim2888/InteractionMEM-TTT
export MODELS_DIR=/path/to/models                      # Qwen3.5-2B, WeMM-Embedding-2B; on Spartan /data/gpfs/projects/punim2888/models
export DATA_DIR=$PROJECT_ROOT/experiments/ovo_bench/data   # fixed: scripts read data/ relative to experiments/ovo_bench
export HF_HOME=/path/to/hf_cache                       # on Spartan /data/gpfs/projects/punim2888/cache/huggingface
export MEMC_MODEL=$MODELS_DIR/Qwen3.5-2B               # picks the Qwen checkpoint (memc.py); default in code is the 9B Spartan path
export PYTHONPATH=$PROJECT_ROOT/experiments/lvu_oracle_ecbench/pylib   # vendored fla 0.5.2 on Spartan; elsewhere pip install it instead
export TRITON_CACHE_DIR=/tmp/triton_$USER              # node-local; shared filesystems give "Stale file handle"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export DECORD_EOF_RETRY_MAX=40960                      # some videos raise decord EOF otherwise
cd $PROJECT_ROOT/experiments/ovo_bench
```
If data live elsewhere, symlink them into `experiments/ovo_bench/data` and `experiments/ovo_bench/results` (scripts build paths
from a base directory `B`, see e.2).

Other switches: `MEMC_DEVMAP=balanced` (split layers over all visible GPUs, long full-KV runs only), `M100_FAC` (':'-separated
per-layer store factors, default B1-like), `M111_SEL` (selection file for `m111w.py`, default `data/vmt/sel.json`).
`SLURM_JOB_ID` / `SLURMD_NODENAME` are only logged; without SLURM the lock holder is named `local`.

### e.2 Hard-coded Spartan paths (documented, not changed)

The current chain is `m111t.py → m106lib → m104one → m104lib → m100lib → m90lib → m78lib → m38lib → memory_splice/memc3 → memc`.
To run elsewhere, edit these lines in a copy (or replace the prefix with one `sed` over the copy):

| file:line | what |
|---|---|
| `m38lib.py:4` | `sys.path.insert(0, '/data/gpfs/.../experiments/memory_splice')` (finds `memc3`/`memc`) |
| `m38lib.py:9`, `m90lib.py:12` | `B = '/data/gpfs/.../experiments/ovo_bench'` (and `MS = .../memory_splice`); everything in the chain inherits `B` |
| `experiments/memory_splice/memc.py:7` | `MODEL` default `/data/gpfs/projects/punim2888/models/Qwen3.5-9B` (overridden by `MEMC_MODEL`) |
| `m111w.py:13`, `m104w.py:12`, `m108w.py:14` | `B` and the WeMM model path `MP = /data/gpfs/projects/punim2888/models/WeMM-Embedding-2B` |
| `an107.py:4`, `an109.py:7`, `an111b.py:5`, `an111v.py:9`, `an111z.py:5`, `a108.py:14` | analysis base `B` |
| `vmt/vmt_build.py:7`, `vmt/vmt_select.py:11`, `vmt/vmt_sel2.py:3`, `vmt/vmt_streams.py:18`, `vmt/vmt_fetch.py:11` | data base |
| `vmt/vmt_fetch.py:12`, `vript/vript_transcode.py:11` | ffmpeg binary `.../envs/videoGen/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux64-v4.2.2` |
| `vript/vript_build.py:10-11`, `vript/vript_fetch.py:8`, `vript/vript_select.py:3`, `vript/vript_transcode.py:10` | Vript data base, Qwen3.5-2B path |
| `data/lvb_full_stream.jsonl` (data file) | every row's `video` field is an absolute path to `experiments/lvu_oracle_ecbench/data/videos_raw/<id>.mp4` |
| `data/vmt/all/v2/` (data dir) | absolute symlinks to `data/vmt/v2/*.mp4` and `data/vript/v2/*.mp4`; recreate them |
| `*.slurm` | Spartan only (Appendix A) |

```bash
# on the new machine, in the copied tree (not in the Spartan checkout):
OLD=/data/gpfs/projects/punim2888/InteractionMEM-TTT
grep -rl "$OLD" experiments/ovo_bench experiments/memory_splice --include=*.py | xargs sed -i "s#$OLD#$PROJECT_ROOT#g"
grep -rl /data/gpfs/projects/punim2888/models experiments --include=*.py | xargs sed -i "s#/data/gpfs/projects/punim2888/models#$MODELS_DIR#g"
sed -i "s#$OLD#$PROJECT_ROOT#g" experiments/ovo_bench/data/lvb_full_stream.jsonl
cd experiments/ovo_bench/data/vmt/all/v2 && for f in *.mp4; do t=$(readlink "$f"); ln -sfn "${t/$OLD/$PROJECT_ROOT}" "$f"; done
```

### e.3 Python environment (Spartan `videoGen`, key packages from `pip list`)

python 3.10.20; torch 2.10.0+cu128 (CUDA 12.8); torchvision 0.25.0; transformers 5.5.4; triton 3.6.0; flash_attn 2.8.3;
flash-linear-attention (`fla`) 0.5.2 (vendored in `experiments/lvu_oracle_ecbench/pylib`, git-ignored, used via `PYTHONPATH`);
decord 0.6.0; accelerate 1.13.0; huggingface_hub 1.11.0; tokenizers 0.22.2; safetensors 0.7.0; qwen-vl-utils 0.0.14;
peft 0.19.1 (not used by the LoRA here, which is custom: `m110lora.py`); numpy 1.26.3; pandas 2.2.3; scipy 1.14.1; av 13.1.0;
opencv-python 4.10.0.84; pillow 10.2.0; datasets 4.0.0; torchcodec 0.5 (does not load FFmpeg there — decode with decord);
imageio-ffmpeg (ffmpeg 4.2.2 binary). `causal-conv1d` is not installed; every job log prints transformers' "fast path is not
available … Falling back to torch implementation" warning, and all reported runs ran with it. WeMM-Embedding-2B is loaded with
`trust_remote_code=True` (its modeling files ship in the model directory).

Untested on another machine, but the matching install would be:
```bash
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.5.4 triton==3.6.0 flash-attn==2.8.3 flash-linear-attention==0.5.2 decord==0.6.0 \
            accelerate==1.13.0 huggingface_hub==1.11.0 qwen-vl-utils==0.0.14 numpy==1.26.3 pandas scipy imageio-ffmpeg
```

**Gated DeltaNet backward on H100:** the fla/Triton backward kernels fail on H100. `m106lib.set_dn()` switches the 18 DeltaNet
layers between `fla` and the torch reference implementation; trainers take `--dn auto` = torch on H100, fla elsewhere, and use
the torch path only for passes with grad (forward passes stay on fla). All 37 logged ovo-111 updates ran with `fla`
(L40S 23, A100 80GB 14; `results/r111/train/log.jsonl`). Older scripts without `--dn` must run training on A100/L40S.

### e.4 Code map (current line; all under `experiments/ovo_bench/`)

| script | role | CLI / inputs → outputs |
|---|---|---|
| `m38lib.py`, `m78lib.py`, `m90lib.py` | video decode (`Vid`), stream input, attention patches, 5-letter scoring | library |
| `m100lib.py` | `stream100`: B1-like stream for any Qwen size, segment budget carve-out | library; env `MEMC_MODEL`, `M100_FAC` |
| `m104lib.py` | 2B + WeMM-2B + `Proj100`; section rules (512 entries, 10 per segment, count-weighted merge); masked cache | library |
| `m104one.py` | one-pass stream with CPU snapshots at every segment end; `write_all` redoes writes from snapshots with grad | library |
| `m106lib.py` | VideoMarathon QA reads as LVBench; DeltaNet backend switch `set_dn` | library; needs `data/vmarathon/qa77.json`, `results/r106/tiles` at import |
| `m104e.py` | **LVBench 314 evaluation** of a projector checkpoint, all reads in one job (base, carved_none, own, other, masked_own/other/none, qonly) | `--part i --nparts n --ckpt <.pt> --outdir results/rNNN/lvb [--smoke k]` → `<outdir>/<video>.jsonl`; reads `data/qsel51.json`, `data/lvb_full_stream.jsonl`, `r47_seed_index.json`, `results/r101/r83v/v/<video>.npz` |
| `m110e.py` | same with the K/V LoRA | same flags + `--cmp <ref dir>`, `--lora_rand` (smoke) |
| `m106t.py`, `m107t.py`, `m110t.py` | ovo-106/107/110 trainers (whole Vript videos, one pass per video) | `--mode train|... --init --out --qper --lr --epochs --val_every --seed --dn --minq --wc --qw --readall` (+ `--lora_*` in m110t) |
| `m109a.py` | attention diagnosis by source and group (forward only) | `--part --nparts --ckpt --outdir --smoke` → `results/r109/att` |
| `m110lora.py` | segment-write-only K/V LoRA | library |
| `m111g.py` | gated separate-softmax section read; evidence-span deletion masks (`make_hm`) | library |
| `m111w.py` | WeMM-2B 30-s tile vectors + option texts for selected videos | `--part --nparts --smoke`; env `M111_SEL` → `results/r111/tiles/<stem>.npz`, `results/r111/text/<stem>.npz` |
| `m111z.py` | stage 0 (headroom, old read) | `--part --nparts --budgets 2048,8192 --out results/r111/stage0 --init --only` |
| `m111b.py` | stage 0b (evidence deletion) | `--part --nparts --budgets --out results/r111/stage0b --stage0 --streams --pad 1.0` |
| `m111v.py` | stage 0 on ~1.5-h concatenated val streams | `--part --nparts --budgets --out --single --only --init` |
| `m111t.py` | **ovo-111 trainer** | `--mode train|smoke|cachecheck|produce|valcache|val`, `--init --out --train --val --pick --buds 2048,4096,8192 --vbud 2048,8192 --lr 1e-4 --gate_lr 1e-2 --wc 1.0 --val_every 50 --seed 111 --dn auto --max_min --part --nparts --ckpt --tag --smoke_stream --checks 1,2,3,4,5 --pad 1.0 --s0b results/r111/stage0b --strict4 --pos a:b --cache 0/1 --wait_lock --cache_wait_min 90 --cache_from` |
| `chk4.py` | smoke check 4 (+5) for ovo-111 on one card | no args |
| `an107.py`, `an109.py`, `an111z.py`, `an111b.py`, `an111v.py`, `a108.py` | analysis scripts; each prints the summary table it writes (`*_out.md`) | `an111v.py <val dir> [out]` or `--traj <dirs> <out>`; `an111z.py <dir> [out]`; `an111b.py <dir> [out]`; `an107.py <train dir> <lvb dir> [ovo-106 lvb dir]` |
| `vmt/*.py`, `vript/*.py`, `vript_text.py` | data builders (e.3/e.6) | see headers |

`streammem/` and `scripts/` (repo root) are a cleaner copy of the 9B pipeline that **no job uses** and that has not passed its
equivalence test; the archived scripts above are the reference.

### e.5 Recipes, resources measured on Spartan

Resources: GPU peak = `torch.cuda.max_memory_allocated` (GB = 10^9 B); host RAM = SLURM MaxRSS from `sacct` (GiB); times from the logs (`results/r111/train/log.jsonl`, `produce.jsonl`), `sacct` Elapsed, or the `*_out.md`.

1. **Evaluate a projector checkpoint on LVBench 314** (own / other / none / masked reads in one job per video set):
   `python m104e.py --part 0 --nparts 6 --ckpt results/r107/train_qw/val_step200.pt --outdir results/rNNN/lvb` for parts 0–5
   (or `--nparts 1`); smoke: `--smoke 3` on the shortest video. LoRA checkpoints: `m110e.py` with the same flags. Then
   `python3 an107.py <train dir> results/rNNN/lvb`. Resources (ovo-107, jobs m107e0–5): 13.6–19.3 min per part (6 parts over 20
   videos) on L40S 48 GB or A100; host RAM 36.3–44.8 GiB. **There is no LVBench script for ovo-111 checkpoints yet** (projector +
   LoRA + gate): it needs an `m111e.py` = `m110e.py` + the gated read of `m111g.py`.
2. **Build new training streams** (CPU except WeMM): `vmt/vmt_build.py` → `data/vmt/qa_time.json`; `vmt/vmt_fetch.py --src an`
   and `--src yc` → `data/vmt/v2/*.mp4` (2 fps, short side 448); `vmt/vmt_select.py` → `qa_final.json`, `split.json`, `sel.json`;
   `m111w.py --part i --nparts n` (GPU) → tiles/text; `vmt/vmt_sel2.py` → `sel_val2.json` (+ `M111_SEL=data/vmt/sel_val2.json python m111w.py`);
   `vmt/vmt_streams.py --splits train,val [--askall 1] [--extra 100] [--pos fillers|uniform] [--tag ...]` → `data/vmt/streams_*.json`.
   WeMM encoding: 24 parts of 5–6 min each on A100-40GB (jobs m111e_*).
3. **Train with cached streams** (ovo-111): smoke first (recipe 4). Producers: `python m111t.py --mode produce --pos 33:41`
   (several in parallel, disjoint ranges) → `results/r111/trcache/<target>.pt/.ok`, `results/r111/train/produce.jsonl`; per stream
   stream 33.4 s, vision 5.0 s, prep 7.1 s (medians, 48 streams, L40S); state file median 2.04 GB (0.83–5.46); host RAM 15.8–22.7 GiB.
   Trainer: `python m111t.py --mode train --cache 1 --cache_from 33 --max_min 62` (exits `EXIT_LOCKED` if another trainer holds
   the lock; resumes from `results/r111/train/state.pt`; stops at `--max_min`); live mode = drop `--cache`. Per update median
   142.7 s (62.1–330.2; of which streaming median 116.7 s), GPU peak 7.0 GB (5.8–7.0), 37 updates on L40S / A100 80GB, host RAM
   24.9–31.9 GiB (m111tr0/1). Validation: `--mode valcache --part i --nparts 4` once (11–14 min per part, host RAM 19.1–22.5 GiB) →
   `results/r111/valcache/`, then `--mode val --ckpt results/r111/train/val_step50.pt --tag step50` → `results/r111/train/val_step50/`
   (29 s per stream, `an111v_step0.md`), then `python3 an111v.py results/r111/train/val_step50`. Stage 0 / 0b: 114 s / 98 s per
   stream (`an111z_stage0_out.md`, `an111b_out.md`), host RAM 15.0–19.4 GiB.
4. **Smoke checks every new training must pass** (`m111t.py --mode smoke --out results/r111/smoke`, `--mode cachecheck`, `chk4.py`):
   (1) g = 0, B = 0 → every read with a section equals the read without one, bitwise, same card; (2) g ≠ 0, random B → reads without a
   section unchanged bitwise; (3) one-pass update from snapshots vs a live-stream reference: gate and LoRA gradient relative L2 < 0.01
   (earlier: ovo-104 0.66% / 0.51%, ovo-110 0.22%, from the ledger); (4) deletion mask equals stage 0b; cachecheck: an update from
   saved states equals the live update. Cross-job noise to expect: right/wrong agreement 207/209 between two runs of the same read,
   bitwise scores only on the same GPU model (`an111b_out.md`); separate reruns differ by about 1 point, so compare inside one job.
5. **Records** (AGENTS.md §4): one frozen report `reports/NN_YYYY-MM-DD_slug.md` per experiment; the ledger row goes to
   `results/rNN/_ledger_row.json`, the lead appends it (header columns only; `frozen_md5` empty), then
   `python3 experiments/tools/check_records.py experiments --freeze` (directory argument required; fills `frozen_md5`, rewrites the
   CSV with LF). RUNNING.md: one row per session. SYNTHESIS.md 16,000-byte cap; closed.md / superseded.md append-only.
   Git: `git pull --rebase --autostash`, `git add <paths>` (never `-A`), commit `<id>: <what>`, push.

### e.6 Moving to a new machine

Sizes from `du -sh --apparent-size` on Spartan, 2026-11-13 (binary units, G = GiB), except the three video subsets, summed with Python in GB = 10^9 B.

| item | size | needed for | regenerate from source |
|---|---|---|---|
| `$MODELS_DIR/Qwen3.5-2B` | 4.3 GB | everything | HF `Qwen/Qwen3.5-2B` |
| `$MODELS_DIR/WeMM-Embedding-2B` | 5.1 GB | new tile vectors only | HF `tencent/WeMM-Embedding-2B` |
| (Qwen3.5-0.8B 1.7 GB, Qwen3.5-9B 19 GB, WeMM-Embedding-9B 18 GB) | — | older experiments | HF |
| 20 LVBench videos of `data/qsel51.json` (in `experiments/lvu_oracle_ecbench/data/videos_raw/`, 58 GB for all 103) | 7.25 GB | LVBench 314 eval | HF `AIWinter/LVBench` zip parts via `experiments/lvu_oracle_ecbench/prep_videos.py` (metadata HF `lmms-lab/LVBench`) |
| `data/lvb_full_stream.jsonl`, `data/qsel51.json`, `r47_seed_index.json` (tracked) | 860 KB, 11 KB | LVBench eval | builder of `lvb_full_stream.jsonl` not identified — copy it |
| `results/r101/r83v/v/` (WeMM-2B tiles, 20 LVBench videos) | 238.7 MB | LVBench eval | `m101w.py` |
| ovo-111 videos: 888 in `data/vmt/v2` + 17 in `data/vript/v2` (905 used by the 4 stream files) | 8.21 + 2.16 GB | ovo-111 | `vmt/vmt_fetch.py` (HF `friedrichor/ActivityNet_Captions` ~42 GB parts, `nguyenminh04/youcook2-videos`); Vript: HF `Mutonix/Vript` via `vript/vript_select.py`, `vript_fetch.py`, `vript_transcode.py` |
| all of `data/vmt/v2` / `data/vript/v2` | 23 GB / 59 GB | rebuilding streams | as above |
| `data/vmt/*.json` | 30 MB | ovo-111 | `vmt/*.py` (recipe 2) |
| `data/vmarathon/qa77.json` | 2.8 MB | imported by `m106lib` | `data/vmarathon/vm_build.py` from HF `jylins/videomarathon` parquet (466 MB dir) |
| `results/r106/tiles`, `results/r111/tiles`, `results/r111/text` | 21 MB, 35 MB, 128 MB | ovo-111 | `m106w.py`, `m111w.py` |
| `results/r107/train_qw/val_step200.pt` | 73 MB | ovo-111 init; ovo-107 eval | ovo-107 training |
| `results/r104/warm/final.pt` | 73 MB | stage 0 / 0b init | ovo-104 warm-up |
| `results/r111/stage0b/` | 435 KB | smoke check 4 | `m111b.py` |
| `results/r111/train/` (state.pt, val_step*.pt, log.jsonl) | — | resuming ovo-111 | — |
| `results/r111/trcache/`, `results/r111/valcache/` | 106 GB, 112 GB | do **not** copy | producers / `--mode valcache` |
| `experiments/memory_splice/data/nextqa` | 6.2 GB | 9B line only | — |

Minimum to reproduce: **LVBench 314 eval** ≈ Qwen3.5-2B + 20 videos + the 3 LVBench files + `results/r101/r83v/v` + a checkpoint
(≈ 12 GB). **ovo-111 training** ≈ Qwen3.5-2B + the 905 videos (+ recreated `data/vmt/all/v2` links) + `data/vmt/*.json` +
`data/vmarathon/qa77.json` + `results/r106/tiles` + `results/r111/{tiles,text,val_pick.json,stage0b}` + the init checkpoint
(≈ 15 GB); caches are rebuilt by the producer and valcache modes.

### e.7 Working preferences that affect experiments (AGENTS.md §5/§9 and the users' standing requests)

Reply in the language the human writes in (Chinese with the current user), in plain words without internal labels; when the user
lists options, recommend one and wait for the pick; no paid API calls without approval; include L40S partitions; save
`val_step<N>.pt` at every validation point (do not rerun training to recover a checkpoint); one number check per experiment
(the analysis script prints the table, the report copies it); never use LVBench for training; do not start other experiments while
doing a requested organisation task.

## f. Open items / next steps

- Tasks ready to hand to another agent: [`tasks/README.md`](../tasks/README.md) (T001: full LVBench, four sizes, full KV vs B1-like).
- **ovo-111 in progress.** At steps 50 / 100 look at (from the val tables): own vs other with the evidence deleted (`del`
  condition), the counts "no segments right → own segments wrong" vs "no segments wrong → own segments right" (rows printed by
  `an111v.py`), and gate values per layer/head (`gates.json`). No LVBench script for the gated model yet (recipe 1).
- ovo-111 has no RUNNING.md row and no report yet; the session running it owns those.
- Postponed (user): segment merge rule alternatives (drop a group, fewer tokens per group, re-merge from kept WeMM vectors,
  detail-coverage-aware order); longer segments; measuring detail–segment redundancy on LVBench; full 1,549-q LVBench.
- SYNTHESIS.md / STATE.md / closed.md need a rewrite for the 2B line (ovo-100..111).
- `e36_edit*` jobs in the queue belong to another project and are held by the user — leave them.

---------------------------------------------------------------------------------------------------------------------------

## Appendix A. Spartan-specific (SLURM)

General cluster notes: [`docs/spartan.md`](spartan.md) (layout, preempt behaviour, `--time`, `#SBATCH` ordering, TRITON cache,
interactive CPU partition). Additions for the 2B line:

- Python: `/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python` (absolute path in every job). Login nodes have
  internet; HF downloads there with `HF_HOME=/data/gpfs/projects/punim2888/cache/huggingface`. Jobs set `HF_HUB_OFFLINE=1`.
- Job wrappers: `m100t.slurm` (generic GPU job: `--export=ALL,SCRIPT=<py>,ARGS=<args>`, sets `MEMC_MODEL` to 2B, `PYTHONPATH`,
  `TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton`; logs `logs/m90_%x_%a_%A.out`), `m100.slurm` (LVBench eval), `m90w.slurm` (WeMM
  encoding), `m111cpu.slurm` (CPU on `sapphire`). Example (copied from `sacct` SubmitLine of job m111tq0):
  `sbatch -J m111tq0 -p gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt --mem=64G --time=01:15:00 --export=ALL,SCRIPT=m111t.py,ARGS=--mode train --cache 1 --cache_from 33 --max_min 62 m100t.slurm`
- Partitions: `gpu-a100-short,gpu-a100,gpu-h100,gpu-l40s,gpu-a100-preempt,gpu-l40s-preempt` (keep L40S and preempt in the list).
  `deeplearn` is a separate QoS and cannot be in the list: submit a twin `-p deeplearn --qos=gpgpudeeplearn --constraint=dlg4|dlg5`
  with the same work and cancel whichever does not start first (names end in `d`, e.g. `m111tq2`). `--dependency=singleton`
  cannot be used for twins. Preempt jobs are cancelled after about 1 h 06 min and not requeued.
- `sbatch --export=ALL,SCRIPT=..,ARGS='...'` splits on commas: a comma inside ARGS (e.g. `--budgets 2048,4096`) silently truncates
  the arguments. Use defaults, ':' separators, or a wrapper script.
- Memory: 48G was enough for 2B stage-0/0b/eval-style reads and producers, 64G for trainers (MaxRSS above); 96G was used for
  LVBench eval. Large requests (e.g. 160G) wait much longer in the queue. `--time` = 1.5–2× the measured runtime.
- When the account submit limit blocks an array (sbatch returns no id), submit the parts as separate jobs in a retry loop and
  check with `squeue`.
- `scontrol top` is denied for normal users. To let one experiment go first, `scontrol hold` the account's other pending jobs (not
  running ones), save their ids, and `scontrol release` them afterwards. Pending jobs can be edited with
  `scontrol update JobId=<id> Partition=... TimeLimit=... MinMemoryNode=<MB>`.
- Agents reach Spartan through the platform's SSH compute target; `call_command` output is cut at 64 KB without an error — read
  big files in chunks.
