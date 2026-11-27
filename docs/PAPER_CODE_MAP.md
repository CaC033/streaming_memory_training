# Paper ↔ code map (2B line, ovo-145 to ovo-154)

Which script produced each table of the ACL draft (repo `RenaGao/-ACL-2027-memory-light-training`, `latex/acl_latex.tex`,
commit `eae9268`, 2026-11-21). All scripts are in `experiments/ovo_bench/`; reports are `experiments/ovo_bench/reports/NNN_*.md`;
per-question outputs sit on Spartan under `experiments/ovo_bench/results/rNNN/` (git-ignored). Numbers in the paper are copied
from the analysis outputs listed here (`results/rNNN/an*_out.md`).

## How a job runs

Every evaluation is one SLURM array of parts over videos, launched as

```
SCRIPT=m153.py ARGS="--part 3 --nparts 20" sbatch --parsable --export=ALL -J m153_3 --time=02:00:00 m153.slurm
```

The `.slurm` files set `MEMC_MODEL` (frozen Qwen3.5-2B), `PYTHONPATH=experiments/lvu_oracle_ecbench/pylib` (flash-linear-attention
0.5.2 installed there with `pip --target`; git-ignored), `TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton`, and run
`$PY $SCRIPT $ARGS` with the `videoGen` conda env. Every eval script writes one `<video>.jsonl` per video (atomic rename) and
skips videos whose file exists, so a killed or pre-empted part is resumed by resubmitting the same command.
Each script's docstring states what it changes relative to its parent script.

## Shared code (what the method is)

| File | Contents |
|---|---|
| `m100lib.py` | `stream100`: the streaming loop with the detail store (later-use score per KV head, store only in full-attention layers 3/7/11 at 2× budget, layers 15/19/23 prefix + 1,024-token recent window, equal-bytes check); `load_proj100` (projector) |
| `m104lib.py` | star-imports `m100lib` and imports `memc` (`../memory_splice/`); `sec_mean` (count-weighted group merging), `groups_for` |
| `m90lib.py` | `nsec_schedule` (segment-section size per chunk), `vision_all`, `qpass` (question read), `lscore5` (letter scores) |
| `m38lib.py` | `Vid` (2 fps frame reader), `build_inp`, `nvis` |
| `m110lora.py` | rank-16 K/V LoRA on the six full-attention layers, active only while segment tokens are written (`install`, `load`, `on`) |
| `m111g.py` | gated two-softmax read of the segment section (`GATE`, `attnG`) |
| `write_pre` (in each eval script) | writes one segment's 10 K/V entries from the prompt-prefix state at the segment's stream positions |

Same-budget baselines (Recent, Random) are not separate code: `m154.py` / `m153.py` build `stream154` from the source of
`stream100` and replace only the retention-score line (`RETSC`: position for Recent, uniform random for Random).

## Training (segment path)

| Stage | Experiment | Code | Output |
|---|---|---|---|
| Stage 1 projector (28,923 Vript segments, 378 streams, λ = 1, 7,231 updates) | ovo-135 (T002) | `tasks/T002_code/` (standalone: `fetch_videos.py` → `transcode.py` → `encode_segments.py` → `prep.py` → `text_embed.py` → `none_ll.py` → `cands.py` → `train.py`; see its README) | `results/r135/returns/T002/stage1/final.pt` |
| Stage 2 K/V adapters (2,221 VideoMarathon questions, 1,000 × 16, seed 118) | ovo-145 | `m145.py` (= `m126.py` with the T002 projector; execs the `m118` training snapshot) + `m145.slurm` | `results/r145/L/final.pt` |
| WeMM 30-s segment vectors | ovo-149/152/153 | `m149w.py` (LVBench), `m152w.py` (OVO-Bench), `m153w.py` (Video-MME) | `results/r149/tiles`, `r152/tiles`, `r153/tiles` |

## Paper tables

| Paper item | Experiment | Eval script | Analysis → output | Report |
|---|---|---|---|---|
| Tab. main, LVBench Recent / Random / Ours (store) | ovo-150 | `m150.py`, `m150.slurm` | `an150.py` → `results/r150/an150_out.md` | `150_2026-11-19_detail_store_ablation_full_lvbench.md` |
| Tab. main, LVBench Ours (store + segments) | ovo-151 | `m151.py`, `m151.slurm` | `an151.py` → `results/r151/an151_out.md` | `151_2026-11-19_segment_side_ablation_full_lvbench.md` |
| Tab. main / Tab. size, LVBench Full KV (0.8B/2B/4B) | ovo-115 (T001) | `m115a.py` (brief `tasks/T001_lvbench_full_kv_vs_b1_four_sizes.md`; run on GCP by a collaborator) | `an115.py`; the GCP outputs (`results/r115/`) are not on Spartan, the numbers are in the report | `115_2026-11-16_lvbench_full_kv_vs_b1.md` |
| Tab. main, Video-MME (all rows), Tab. vmme | ovo-153 | `m153.py`, `m153.slurm` (8K rows added mid-run; earlier version in `results/r153/old_scripts/`; fill pass `--only8k --vlist --gpu`) | `an153.py` → `results/r153/an153_out.md` | `153_2026-11-21_videomme_8k_baselines.md` |
| Tab. main, OVO-Bench Full KV / Ours (store) / Ours (store + segments) | ovo-152 | `m152.py`, `m152.slurm` | `an152.py 152` → `results/r152/an152_out.md` | `152_2026-11-19_ovo_bench_baselines_best.md` |
| Tab. main, OVO-Bench Recent / Random | ovo-154 (+ same-GPU rerun) | `m154.py`, `m154g.py`, `m154.slurm` | `an154g.py` → `results/r154/an154g_out.md` | `154_2026-11-20_ovo_bench_8k_baselines.md` (addendum) |
| Tab. ablation (detail store) | ovo-150 | `m150.py` | `an150.py` | report 150 |
| Tab. segments (gates, w/o adapters, earlier write path, own vs other) | ovo-151 | `m151.py` | `an151.py` | report 151 |
| Single-segment read (§ segments) | ovo-145 | `m145.py` eval part | `an145.py` → `results/r145/an145_out.md` | `145_2026-11-18_lora_on_t002_projector.md` |
| Option-preference analysis (§ analysis) | – | `analysis_option_bias_20261121.py`, `analysis_pickA_20261121.py` (read the ovo-149 and ovo-153 outputs; no GPU) | `results/r153/option_bias_out.txt` | report 153 erratum |
| Appendix "Development subset" (314 LVBench questions) | ovo-100 to ovo-127 | `m100*.py` … `m127.py` | see each report | reports 100–127 |

## Per-question answers in git

The answers behind the main-text tables are committed (force-added past `.gitignore`) as one table per experiment,
`experiments/ovo_bench/results/rNNN/answers_<set>.csv`. Each row is one question: `id`, `video`, `task` (`track` for OVO-Bench and
Video-MME), `gt`, and one column per condition and option order, `<condition>@o<k>`, holding the option the model chose as its
original letter (A-E). `o0` is the original option order used in the tables; `o1`-`o3` are the cyclic rotations
(`rot(x, k)` in the eval scripts). Condition names are those of each eval script and report. Scores are not included; the
`an*_out` files next to the tables are the analysis outputs the paper numbers are copied from.

| Paper item | Experiment | Answers |
|---|---|---|
| Tab. main / Tab. ablation, LVBench | ovo-150 | `r150/answers_lvb.csv` (1,549 q), `r150/an150_out.md` |
| Tab. main / Tab. segments, LVBench + segments | ovo-151 | `r151/answers_lvb.csv` (1,549 q), `r151/an151_out.md` |
| Tab. main, OVO-Bench Full KV / Ours | ovo-152 | `r152/answers_ovo.csv` (1,468 q), `r152/an152_out.md` |
| Tab. main / Tab. vmme, Video-MME | ovo-153 | `r153/answers_vmme.csv` (2,700 q), `r153/answers_vmme_b.csv` (390 q, 8K fill pass, merged by question id), `r153/an153_out.md`, `r153/option_bias_out.txt` |
| Tab. main, OVO-Bench Recent / Random | ovo-154 | `r154/answers_ovo.csv` (1,468 q), `r154/answers_ovo_g.csv` (856 q, same-GPU rerun, replaces those rows), `r154/an154_out.md`, `r154/an154g_out.md` |
| Tab. ablation (score, read layers) | ovo-155 | `r155/answers_lvb.csv`, `r155/an155_out.md` |
| Tab. main DeltaS (2B) / Tab. ablation DeltaS score | ovo-156 | `r156/answers_lvb.csv`, `r156/an156_out.md` |
| Tab. ablation (one selection for all units) | ovo-157 | `r157/answers_lvb.csv`, `r157/an157_out.md` |
| Tab. ablation (budgets) | ovo-158 | `r158/answers_lvb.csv`, `r158/an158_out.md` |
| Tab. ablation (late layers' share unused) | ovo-159 | `r159/answers_lvb.csv`, `r159/an159_out.md` |
| Tab. 9b_budget (9B) | ovo-70 | `r70/answers_v.csv` (original order only), `r70/an70_out.txt` |

LVBench Full KV for 0.8B/2B/4B (ovo-115, Tab. size) ran on GCP; its per-question files are not on Spartan and not in git.

## Not in git

Data (`data/`, `experiments/ovo_bench/data/`), per-question scores and other results (`results/`), logs and weights are on Spartan at the same
relative paths under `/data/gpfs/projects/punim2888/InteractionMEM-TTT/`. Public sources are downloaded, not copied:
LVBench, Video-MME (HF `lmms-lab/Video-MME`), OVO-Bench, Vript, VideoMarathon, `Qwen/Qwen3.5-2B`, `tencent/WeMM-Embedding-2B`.
