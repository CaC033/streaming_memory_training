## Semantic merging of fixed 16 s chunks (2026-10-24, overnight)

Input is fixed 16 s chunks; semantics enter only through which unit an evicted chunk is merged into. Compressor = QA-only writer (c6_time) for all
rules, so only grouping differs. Decisions are made on QA accuracy.

**Step 1: offline rule search (feat_seg.py → results/segfeat; seg_sim.py → results/segsim*_K*.csv)**
- Per-chunk features: mean visual state at the 8 full-attention layer inputs. Metrics: both evidence visits in one unit, evidence coverage and purity of the evidence unit.
- Train streams, 4 units:
  - fixed time: visits in one unit 0.24, coverage 0.60, purity 0.62;
  - centered cosine threshold (layer 23, threshold 0.8–0.9): 0.96, 0.82–0.84, 0.75.
- Uncentered features collapse into one unit, the earlier failure mode. Centering by the running stream mean is the key.

**Step 2: QA of similarity merging across time (ev_route.py, rules1 → results/evrt)**
- Grouping metrics improve a lot, but QA is −0.010 to −0.013 vs fixed time (memory + raw 512); the collapsed variant is −0.022 without evidence details.
- Breakfast (bf_route.py → results/bf_route2_K4.csv): centered rules reach dish ARI 0.57–0.64 vs 0.13 for fixed time, but action ARI 0.03–0.07 vs 0.26. Similarity merging across time breaks temporally contiguous events.

**Step 3: oracle groupings (results/evrt2, evrt3; 300 test streams)**

Each value is minus fixed time.

| Oracle grouping | Units | Memory alone | Memory + raw | Without evidence details |
|---|---|---|---|---|
| Each evidence visit in its own pure unit | 4 | +0.019 [+0.001, +0.037] | +0.009 | +0.022 [+0.007, +0.038] |
| All evidence in one pure unit | 4 | +0.004 | −0.001 | +0.012 |
| True content boundaries | 4 | 0.000 | | |
| True content boundaries | 8 | | | +0.012 |

- Lesson: units should be contiguous and pure; revisits with complementary content should not be merged; capacity (number of units) matters.

**Step 4: boundary detection (bnd_auc.py, bnd_q.py)**
- 1 − cosine of consecutive chunks' mean visual state (raw) detects true content switches with AUC 0.96–0.985 at every layer.
- At layer 23 with threshold 0.08: recall 0.93, false alarms 0.07.

**Step 5: large evaluation (rules4; 900 held-out interrupt_train streams not used by any writer + 300 test streams = 1199 streams, 2132 asks; results/evrt4)**

Each value is minus fixed time with the same number of units.

| Rule | Units | Memory alone | Memory + raw (576 − 16K) | Without evidence details |
|---|---|---|---|---|
| Detected boundaries + merge most similar adjacent pair (centered) | 16 | +0.016 [+0.006, +0.026] | +0.010 [+0.000, +0.019] | +0.023 [+0.012, +0.033] |
| Same | 8 | +0.011 [+0.002, +0.020] | +0.004 | +0.015 [+0.006, +0.025] |
| Oracle content boundaries | 16 | +0.014 | +0.012 | +0.025 |
| Oracle content boundaries | 8 | +0.005 | +0.005 | +0.016 |
| Adjacent-only similarity merging (no boundary detection) | 8 / 16 | +0.011 / +0.012 | 0.000 | +0.013 / +0.011 |
| Same | 4 | ≈0 | ≈0 | ≈0 |

- Versus raw 576 at the same total:
  - without evidence details: +0.077 (8 units) / +0.087 (16 units) for detected boundaries, vs +0.063 / +0.065 for fixed time;
  - with details: −0.008 (8 units) / −0.017 (16 units).
- LVBench (lvb_route.py, results/lvrt; QA-only writer, 4 or 16 units): all rules within ±0.006 of fixed time. Memory alone is below window-only there, so grouping cannot matter.

**Conclusion so far**

The semantic merge that works on fixed chunks is boundary-based:
1. start a new unit when the consecutive-chunk visual change exceeds a threshold;
2. at capacity merge the most similar adjacent pair (features centered by the running stream mean);
3. never merge across time.

It matches oracle content boundaries and needs enough units (8–16) to show.

**In progress:** fine-tunes from c6_time with the matching grouping at 8 units (train_c4.py; runs/c8_bound8 with route 'bound' added to memc4.Writer4, vs runs/c8_time8). They will be evaluated as a 2×2 grid of training grouping × eval grouping.

**Step 6: training grouping × evaluation grouping (8 units, memory 128 + raw 448 = 576; results/evrt5; 1199 streams, 2132 asks)**

Writers fine-tuned from c6_time on 400 interrupt_train samples (train_c4.py, evidence-detail dropout 0.5): runs/c8_time8 (fixed time) and runs/c8_bound8 (route 'bound': detected boundaries at threshold 0.08, merge most similar adjacent pair).

| Writer \ eval grouping | Fixed time: memory alone | Fixed time: memory + raw 448 | Fixed time: without evidence details | Detected boundaries: memory alone | Detected boundaries: memory + raw 448 | Detected boundaries: without evidence details |
|---|---|---|---|---|---|---|
| Original c6_time | 0.584 | 0.645 | 0.577 | 0.596 | 0.645 | 0.593 |
| Fine-tuned, fixed time | 0.599 | 0.659 | 0.597 | 0.618 | 0.659 | 0.611 |
| Fine-tuned, boundary | 0.599 | 0.665 | 0.589 | 0.622 | 0.673 | 0.613 |

Baselines: raw 576 = 0.661, raw 448 = 0.639, window only = 0.523.

- Matched boundary minus matched fixed time:
  - memory alone +0.023 [+0.012, +0.035];
  - memory + raw +0.013 [+0.003, +0.023];
  - without evidence details +0.016 [+0.005, +0.028].
- Boundary-trained, boundary-eval memory + raw 448 minus raw 576: +0.012 [−0.002, +0.026]. This is the first positive point estimate for general memory + details over details alone at the same total. The fixed-time matched version gives −0.001.
- Without evidence details, minus raw 576: +0.097 (boundary matched) vs +0.081 (fixed-time matched).

**Next:**
- longer training (800 samples; runs/c8_bound8L vs c8_time8L);
- matched comparison at 16 units (memory 256 + raw 320; runs/c8_bound16 vs c8_time16).

**Step 7: longer training and 16 units (results/evrt6; same 1199 streams)**

| Writer (matched train/eval grouping) | Memory alone | Memory + raw (576 − 16K) | Without evidence details |
|---|---|---|---|
| 8 units, 800 samples, fixed time | 0.587 | 0.648 | 0.582 |
| 8 units, 800 samples, boundary merging | 0.619 | 0.666 | 0.621 |
| 16 units, 400 samples, fixed time | 0.600 | 0.645 | 0.600 |
| 16 units, 400 samples, boundary merging | 0.624 | 0.664 | 0.624 |

Baselines: raw 576 = 0.662; raw 576 without evidence details = 0.517.

- Boundary minus fixed time:
  - 8 units / 800 samples: memory alone +0.032 [+0.021, +0.043], memory + raw +0.017 [+0.007, +0.028], without evidence details +0.040 [+0.028, +0.052];
  - 16 units / 400 samples: +0.024 / +0.019 / +0.023 (all significant).
- Versus raw 576 at the same total:
  - with details: boundary +0.004 (8 units) / +0.002 (16 units), i.e. break-even; fixed time −0.014 / −0.016;
  - without evidence details: boundary +0.105 / +0.107 vs fixed time +0.065 / +0.083.
- The 8-unit / 400-sample result of +0.012 vs raw 576 (step 6) did not grow with longer training (+0.004 here). Treat memory + details vs details at equal total as break-even, not a gain.

**Breakfast check of boundary detection on natural action boundaries (bf_route.py, results/bf_route3_K*.csv)**
- Visual-change boundaries do not find action boundaries within one kitchen: action ARI 0.11–0.13 vs fixed time 0.21–0.26.
- The working rule detects content or scene switches (as in the interrupted splices), not fine-grained actions.

**Step 8: LVBench with the boundary-trained writer (lvb_route.py → results/lvrt2; 8 units, memory 128 + raw 3968)**
- Boundary minus fixed time:
  - fine-tuned writers: memory alone +0.004, memory (key gain 0.5) + raw −0.004;
  - original writer: −0.004 / −0.004.
- Memory alone is still below window-only (−0.008 to −0.014).
- No transfer to LVBench. The writers are trained on NExT-QA splices whose boundaries are content switches; on hour-long natural videos the memory itself carries little usable content.

**Overall (semantic merging)**
- The working semantic merge of fixed chunks is boundary-based and contiguous.
- It gives significant QA gains over fixed-time merging on interrupted splices: +0.017 to +0.040, larger when trained with the same grouping and with 8–16 units.
- It turns memory + details from a net cost (−0.015) into break-even against details alone at the same total.
- Not yet shown: natural event boundaries (Breakfast actions) and natural long video (LVBench).
