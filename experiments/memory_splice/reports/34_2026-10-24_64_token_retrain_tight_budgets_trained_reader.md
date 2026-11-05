## 64-token retrain, tight budgets, trained reader (2026-10-24)

**64-token units retrained with diverse queries (rec64n, tile noise 1.0; ev_m64.py)**
- Cosine between a query and its copies: 0.70 (old checkpoint: 0.9998).
- Memory alone minus window only: +0.059 (16 tokens), +0.065 (old 64), +0.070 (new 64). The new 64 is +0.011 over 16 tokens (n.s.).
- Memory + raw 320 minus raw 576: −0.012 (n.s.). Without evidence details: +0.044.
- Raw details saturate: raw 512 = raw 576 = 0.662, raw 320 = 0.628.

**Total budgets where details are not saturated (ev_budget.py, results/evbud)**
- Raw only: 64 → 0.574, 128 → 0.593, 192 → 0.610, 256 → 0.616, 320 → 0.635, 512 → 0.655, 576 → 0.665. Window only 0.544.
- Memory (16 × 4) + raw (total − 64) minus raw total (QA-only / reconstruction writer):

  | Total | QA-only | Reconstruction |
  |---|---|---|
  | 128 | +0.019 | +0.020 |
  | 192 | +0.009 | +0.016 |
  | 320 | +0.003 | +0.009 |
  | 576 | −0.003 | +0.004 |

  All single points are n.s. (CI ±0.03), but the trend is monotone in both writers.
- Without evidence details: +0.037 to +0.053 at every budget (all significant).
- Memory alone (64 tokens) minus raw 64: +0.031 [−0.003, +0.068] (QA-only), +0.022 (reconstruction). 64 memory tokens are worth about 128–192 raw tokens.

**Trained reader (reader_c.py, runs/reader_c, results/reader_c)**
- Setup:
  - Two LoRA readers (r=16, q/k/v/o of the 8 full-attention layers, active only while the question is read), trained on 1259 interrupt_train samples.
  - Reader A is trained on raw 576. Reader B is trained on memory (QA-only writer, 4 × 16) + raw 512.
  - Evidence-detail dropout 0.5; loss = KL to the full-KV teacher + 0.5 CE.
- Main comparison: reader B on memory + raw 512 = 0.686 vs reader A on raw 576 = 0.689, difference −0.002 [−0.024, +0.020].
- With all details, reader B on own memory minus another video's memory: −0.005 [−0.021, +0.012]. With details present, even the trained reader does not use memory content.
  - Reader B on raw 512 without memory gives 0.670; another video's memory restores 0.689. That gap is a format effect, not content.
- Without evidence details:
  - reader B (memory + raw 512) minus reader A (raw 576): +0.029 [+0.002, +0.056];
  - own minus other video memory: +0.024 [+0.002, +0.044];
  - for the base model the same comparison is +0.038. Training the reader did not enlarge the memory benefit.
- Reader gains over the base model:
  - reader A on raw 576: +0.022;
  - reader A on window only: +0.042 (answer prior / style);
  - reader B on memory + raw 512: +0.026.

**Conclusion**
- A trained reader does not unlock additive value of the general memory when details are present. The memory's information is redundant with the retained details for these questions; it is not merely unreadable.
- The memory's value is compensation: it grows as details become scarce or lost, and is roughly zero when details are adequate.
- Untested parts of the idea:
  - a real semantic segmentation (cosine units had purity 0.25; fixed-time units were used);
  - questions that need cross-segment aggregation.
