# Running on Spartan (punim2888)

## Layout
- Project root: `/data/gpfs/projects/punim2888/InteractionMEM-TTT/` (= this repo's root; data/results/logs are untracked).
- Shared pretrained models: `/data/gpfs/projects/punim2888/models/<name>` (e.g. `Qwen3.5-9B`). The project's `models/` holds only symlinks and own weights.
- Python: `/data/gpfs/projects/punim2888/anaconda3/envs/videoGen/bin/python` (transformers 5.5.4; no vLLM, no flash-linear-attention, so
  DeltaNet layers use the torch path). Always call this absolute path in SLURM scripts; bare `python` resolves to the system one.
  Jobs also set `PYTHONPATH=$ROOT/experiments/lvu_oracle_ecbench/pylib`. Decoding with torchcodec fails in videoGen; use decord (as the code does).
- HF downloads on the login node (it has internet): `HF_HOME=/data/gpfs/projects/punim2888/cache/huggingface`. Jobs run with `HF_HUB_OFFLINE=1`.
- Quota 1,501 GB, no scratch. Large datasets only in batches or subsets.

## Data
- LVBench videos: `experiments/lvu_oracle_ecbench/data/videos_raw/<youtube_id>.mp4` (103 videos).
- LVBench questions, streaming format with evidence spans `ev_a/ev_b`: `experiments/ovo_bench/data/lvb_full_stream.jsonl` (1,549 q).
  2 questions have no evidence span and 4 have an inverted one; exclude them from evidence analyses.
- OVO-Bench: `experiments/ovo_bench/data/` (see `experiments/ovo_bench/README.md`).
- Reference per-question results (main setting): `experiments/ovo_bench/results/lvb_main` + `lvb_topup`
  (`store_use_b0_M8192` = detail store A, `full_use_b0_M8192` = full KV, `window_*` = recent window only, `deltas_*` = DeltaS reproduction).
  Some `*.jsonl` names are directories (donor snapshots): filter globs with `os.path.isfile`.

## SLURM rules
- Partitions: forward-only jobs list several, including preempt ones:
  `-p gpu-a100-short,gpu-a100,gpu-h100,gpu-a100-preempt,gpu-l40s,gpu-l40s-preempt`. Training with Gated DeltaNet backward fails on
  gpu-h100 (Triton version): A100 partitions only. `--exclude=spartan-gpgpu098` (A100 40 GB) when a job needs 80 GB.
- Preempt partitions cancel jobs after ~1 h 06 min (state PREEMPTED, not requeued even with `--requeue`). Scripts must resume from
  existing outputs; resubmit lost parts by hand.
- `--time` = 1.5–2x the measured runtime of comparable jobs (e.g. 50 min for parts that took 18–29 min). Do not default to hours.
  Group parts so one job loads the model once and runs ~45–55 min; submit tens of jobs, not hundreds.
- gpu-a100-short: max 4 h, `--mem` ≤ 120G (above 123,750M the job is silently moved to the long queue).
- All `#SBATCH` lines must come before the first command, otherwise they are silently ignored.
- Set `TRITON_CACHE_DIR=/tmp/$SLURM_JOB_ID/triton` (node-local), else parallel jobs hit "Stale file handle" on GPFS.
- Memory: full KV on videos > ~4,000–4,400 s at 2 fps OOMs on 80 GB (peak ~57 GB plus copies kept for restoring); use
  `MEMC_DEVMAP=balanced` with 2 GPUs, or skip-and-resume. L40S (46 GB) and A100-40 cannot hold ~300k-token full caches.
- Pending jobs can be edited: `scontrol update JobId=<id> Partition=... TimeLimit=... MinMemoryNode=<MB>`.
- CPU jobs: `interactive` partition usually starts at once (1 running / 3 submitted per user, 8 CPU, 72G, no arrays); sapphire may wait days.
- Templates: `scripts/slurm/gpu_job.slurm`.
- Newer SLURM notes for the 2B line (deeplearn twins, `--export` comma pitfall, submit limit, hold/release, memory sizes, H100 with `--dn auto`): `docs/HANDOFF.md` Appendix A.

## Login-node habits
- Login nodes do not share `/tmp`; put temporary scripts and outputs under the project directory.
- YouTube ids starting with `-`: pass `--videos=<list>` (with `=`), otherwise the list is parsed as empty and every part runs all videos.
