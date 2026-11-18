# ovo-135 — Full Vript Stage-1 projector (T002)

One run of the ovo-125 projector recipe in `tasks/T002_code/`, revision `9a21226d9d2acd7d39e735125f4e14ec59c5ee67`. Frozen Qwen3.5-2B and WeMM-Embedding-2B, equal description and ranking weights, seed and stream order seed 104, teacher temperature 0.061792878434062. Finished all 7,231 planned updates over 378 training streams and 28,923 segments (28,857 with ranking targets). The final projector uses the last update and learned temperature 0.3940082.

| Step | Matched description CE | Other-segment description CE | Groups with lower matched CE |
| ---: | ---: | ---: | ---: |
| 500 | 2.1807 | 2.3897 | 396/400 |
| 7,000 | 2.0529 | 2.5151 | 400/400 |

Validation used 400 groups from 17 held-out streams. The last validation ran at step 7,000. The matched-description control checks the training objective. Downstream QA was outside T002.

Google Cloud instances in `us-central1-a`: `t002-prep` prepared inputs, `t002-gpu` (A100 40 GB) ran the one-update smoke and full training, and `t002-encode-b` (Spot A100) and `t002-encode-c` (L4) assisted feature encoding. The Spot worker was preempted after returning 11 of 24 streams. The primary A100 encoded its remaining 13 streams. Timed updates and validations used 5.13 GPU-hours, excluding encoding, smoke and VM overhead.

The 172 supplied WeMM files were reused and 223 were generated. The repeated primary-A100 encode of the reference video was bitwise identical. Against the supplied file, minimum cosine was 0.99850 and 10 of 69 segments were below 0.999. The smoke test on the auxiliary workers compared against the newly generated primary-A100 reference.

Artifacts in `experiments/ovo_bench/results/r135/returns/T002/`: final projector, resumable state, 29 periodic checkpoints, candidate metadata, training and validation logs, preparation logs, and 223 new feature files. All 321 files on the SHA-256 manifest were verified after transfer. The cloud copy is on persistent disk `t002-data` under `/mnt/t002/returns/T002/`.

Verdict: kept the completed checkpoint for downstream evaluation.

## Erratum (2026-11-18)

Cloud cleanup completed at the user’s request after local verification. The earlier statement about the cloud copy is superseded by this record. All five experiment VMs, the temporary CPU audit VM, and nine disks were deleted. Final inventories have zero instances, disks, snapshots, reserved addresses, GPU reservations, instance templates and forwarding rules in project virtual-door-488705-h4.

The 321-file return bundle was rechecked locally. Additional archives under results/r135/cloud-cleanup preserve 4,886 files of prepared inputs, features, smoke checkpoints, exact code, environment versions and logs, including the earlier grouping experiment. Archive hashes and every payload were verified. Two unreadable unfinished Spot files (v0344/v0346) have complete, verified main-run replacements in the return bundle. Source videos, transcodes, public model copies and software caches were reproducible copies removed with the disks. Backup manifests, verification results, source video inventory and cloud deletion records are saved locally. The user will upload the return bundle manually.
