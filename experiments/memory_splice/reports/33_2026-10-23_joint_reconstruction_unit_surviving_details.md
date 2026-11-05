## Joint reconstruction: unit + surviving details (train_c8.py → runs/jrec16, 2026-10-23)

- **Objective.** Each unit, together with the raw details that survive for its chunks, must reproduce the attention output and mass of the full chunks (own-token and future probes). Everything else is as in rec16 (init c6_time, 800 samples, raw cap 512, evidence-detail dropout 0.5).
- **Training log.** The logged error (unit + details) went 0.75 → about 1.05 → 0.59. rec16's logged 0.593 is the unit-alone error, so the equal values are a coincidence between different quantities.

**Reconstruction check (rec_check.py → results/rec_check.json; 20 train and 20 test samples, same store as in training, evidence details kept)**

The raw store returns on average 128 detail tokens per unit, so details do enter the loss. Unit error is the relative attention-output error.

| Setting | rec16 | jrec16 |
|---|---|---|
| Train: unit alone | 0.562 | 0.767 |
| Train: unit + details | 0.513 | 0.484 |
| Train: details alone | 0.869 | 0.871 |
| Test: unit alone | 0.574 | 0.783 |
| Test: unit + details | 0.698 | 0.651 |
| Test: details alone | 1.24 | 1.26 |

- The joint objective works as intended in reconstruction space: the unit leans on the details.
- On test streams (twice the tokens per unit), adding details to an rec16 unit makes the error worse than the unit alone. The overlap is visible in attention space even though it did not show up in QA.
- The learned queries of the two checkpoints have cosine 0.998. Key gain: rec16 1.18, jrec16 1.12.

**QA (ev_j.py, lvb_j.py; one run with all three writers)**
- Splices, memory + raw 512 minus raw 576:
  - all details present: +0.001 / +0.006 / +0.003 (QA-only, reconstruction, joint);
  - without evidence details: +0.044 / +0.037 / +0.038.
- Joint minus reconstruction: −0.002 [−0.020, +0.014] with all details, +0.001 without evidence details.
- LVBench, memory + raw 4032 minus raw 4032 (QA-only / reconstruction / joint):
  - key gain 1.0: −0.015 / −0.019 / −0.015;
  - key gain 0.5: −0.003 / −0.003 / +0.002.

**Conclusion.** The joint objective changes reconstruction behaviour (unit + details error −0.03 to −0.05) but not QA. All three writers give the same QA pattern: about +0.04 when evidence details are missing, about 0 when they are present, and harm on LVBench at gain 1. The training objective of the writer is not what limits QA. Reconstruction under chunk and future probes again does not transfer to answers.

**Follow-up.** 64-token units retrained with tile noise 1.0 × the query standard deviation (runs/rec64n, job 33728564). The earlier 64-token checkpoints were 16 duplicated tokens.
