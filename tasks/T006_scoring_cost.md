# T006 — Cost of scoring: time and memory per chunk (2B and 9B)

Status: **In progress by Bryan (with Claude): 2026-12-24: moved from the GPU handoff to Spartan, m164_ab.slurm, 2B 37538236 / 9B 37538237 (gpu-a100-short)**  (one of: In progress by <name> · Incomplete · Deleted · Done)
Priority: **High** · Category (token life cycle): **evaluation, controls and diagnosis**
Stage: **approved by Bryan 2026-12-04; script written, not yet smoke-tested.** Experiment id: **ovo-164**. Proposer: Bryan (with Claude).
Measurement only: no questions, no accuracy claim.


## 0. Claim, expected result, and what each outcome means (review 2026-12-05)
**Claim.** Scoring and selection cost little time per second of video, and memory stays flat while Full KV grows.
**Why run it.** Reviewers of memory methods ask for cost; the paper has no numbers (Limitations).
**Expected.** Later-Use adds ~10–30% time per chunk over plain decoding (128 sampled queries per chunk); peak memory flat; Full KV
memory grows with video length; DeltaS similar cost to Later-Use.
| Outcome | Meaning | Action |
|---|---|---|
| overhead ≤ ~30% | cost is not a weakness | one sentence + small table |
| overhead > ~50% | a real limitation | state it; note fewer sampled queries as a fix (no new run unless humans ask) |
Always useful: every outcome goes into the paper.

## 1. Why
Limitations says "no latency numbers" and §3 does not state what the later-use score costs. A reviewer of a memory method will ask how much
time and GPU memory scoring and selection add per second of video, compared with keeping everything and with DeltaS.

## 2. Prior check
No ledger row measures per-chunk time. Report rows only hold whole-stream seconds per video (`sec` in the ovo-150..160 outputs), with
mixed GPU types. `check_loop.py` output: to paste here before submitting.

## 3. What is measured
Per chunk (1 s of video), with `torch.cuda.synchronize()` around each part (no numerical change to the stream):
- encode: forward of the chunk; score: later-use attention (or DeltaS state change); select: recent-window exit, top-k, cache gather;
- peak GPU memory; vision encoding time per video (done once, before the streams).
Streams: Full KV (encode only, nothing removed), Later-Use Memory, DeltaS (our implementation).
Videos: 5 LVBench videos at the 0 / 25 / 50 / 75 / 100% points of length. Models: Qwen3.5-2B and 9B, separate jobs.
For DeltaS the state copy before the forward is counted in encode.

## 4. Code and commands (`experiments/ovo_bench/`)
`m164.py` (= `m162.py` stream code + timers + new main), `m164_2B.slurm`, `m164_9B.slurm` (A100 partitions only, 4 h, not preemptible).
Smoke: `sbatch --export=ALL,SMOKE=1 m164_2B.slurm` (shortest video, outputs `results/r164_smoke/`). Before `sbatch`:
`mkdir -p results/r164/logs`.

## 5. Checks
The timed Later-Use Memory stream must keep the same number of entries as an untimed run (timers only synchronise). Report the GPU name
from each output; drop any run not on A100.

## 6. Resources
About **2 GPU-h** in total (5 videos × 3 streams × 2 models; the longest 9B Full KV stream dominates). Approved by Bryan 2026-12-04.

## 7. Deliverables
Report `reports/164_<date>_scoring_cost.md`, ledger row; appendix table: rows = model × stream, columns = encode / score / select seconds
per chunk, overhead of scoring over Full KV encode (%), peak GB; one sentence in §3 and an update to Limitations.
