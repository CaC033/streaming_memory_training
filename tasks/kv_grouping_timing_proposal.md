# When to group similar visual KVs

**Archived after the QA pilot.** The executable code and analysis are preserved in git commit `512bb97`. The current branch keeps the proposal, experiment record, and report. The commands below document the original runs and use the archived revision.

**Prior check.** ms-48 and ms-54 found benefits from grouping and keeping a real representative in the older shared store. The current B1 detail store ranks individual KVs per layer and KV head. In ovo-66, that per-head approach scored 855 versus 838 for the older grouped store at the same budget, with a CI that included zero (SYNTHESIS §2). That comparison changed both head sharing and grouping. T001 (ovo-115) provides the full LVBench B1 reference. The closed direction on synthesized keys and values motivates using original entries throughout this test.

direction: per-head detail retention with temporal grouping
level: 1
new evidence: The older grouped store sums attention within one chunk when memory fills, while B1 ranks individual entries. Neither comparison varies when cross-chunk grouping takes effect within the same per-head store at matched bytes.

## Hypothesis

Repeated views of the same evidence can each fall below the eviction cutoff despite receiving enough combined later-use attention to earn a slot. Pooling their scores as entries leave the recent window should preserve more useful evidence than waiting for memory pressure, and the effect should be larger for similarity groups than for size- and time-matched random groups.

## Timing variants

| Variant | When groups are identified | When grouping changes the stored KVs | What the comparison asks |
|---|---|---|---|
| B1 baseline | Individual entries | Standard per-head admission and eviction | What survives token-level ranking? |
| At memory pressure | Match adjacent-chunk candidates in the old store and the outgoing chunk when admission would exceed the byte cap | Pool scores, retain one real representative per group, then rank any entries still competing for space | Does grouping at eviction help at all, with the B1 per-head layout? |
| At recent-window exit | Run the same matching on the outgoing chunk and eligible entries in the old store as each chunk leaves the recent window | Pool scores and commit representatives before ranking or evicting, even with free capacity | Does earlier consolidation preserve groups or free slots for other details? |
| During the recent window | Form provisional groups when the second matching chunk arrives. Accumulate attention over the original entries and the same scoring window | Commit representatives at recent-window exit, as above | Does observing membership earlier recover groups whose members would no longer be available to match at exit? |

Compare memory pressure with recent-window exit first. Both match only currently retained KVs and the outgoing chunk, within the same fixed temporal radius. The arrival-time variant can match intact entries while both chunks are still recent. If it yields identical membership and pools the same score contributions as the exit variant, it should produce identical rankings. Verify this with a fixed trace before running it.

A follow-up could move **physical replacement** inside the recent window after a repeated match. That makes subsequent queries attend to a different cache and answers a separate question. Compare it with the provisional-groups variant using the same matching rule. A count bias of `log(group size)` would preserve the group's softmax mass for identical keys. Keep any bias comparison separate because near-duplicates can differ in position and value. Leave physical replacement out of the first pilot.

## Matched comparison

- Start with frozen Qwen3.5-2B, the B1 layer allocation, and the established 2 fps and recent-window settings. Compare arms per video in one job with the same query samples, scoring window, answer pass and question order. Keep grouping specific to each layer and KV head.
- Start with matches from adjacent chunks only. Use one similarity rule and threshold across the timing variants, calibrated on a synthetic trace or non-evaluation video. Use a bounded candidate set and deterministic ties. Retain the real KV with the highest individual score. Sum the later-use scores of members so each token contributes once. Keep a group tally for ranking, without applying it as an answer-pass logit bias.
- Count group metadata and any extra persistent candidate state against the same byte ceiling. Keep the recent window intact for the first comparison. Process frames once and seal the store before the question. Use only online information to choose what to keep.
- For the content control, run the same pooling with random groups matched on member count and temporal distance within each layer and KV head. This tests whether similarity matters beyond freeing slots. Also report how pooled scores depend on group size and how often a large group wins over brief evidence. A mean-score diagnostic can distinguish a benefit from pooled evidence from a general preference for larger groups.

## Checks and decision

1. On a fixed trace, check that a group with high combined attention and low individual scores survives the group cutoff, contributions are counted once, and equal membership produces equal scores across schedules. On a one-video smoke run, require bit-for-bit baseline results with grouping disabled and with singleton groups under the matching budgets. Have someone who did not write the code review the comparison before GPU submission.
2. On a small paired LVBench pilot, record the fraction of groups whose members would all lose at the token cutoff but whose pooled score would qualify, and whether the retained representative overlaps annotated evidence. Use annotations only for measurement. Record the actual lead time from grouping to the first affected eviction, active bytes, number of representatives, and processing time. If the pressure and exit schedules make essentially the same decisions, timing is not an informative axis in that setting.
3. If the pilot separates the schedules and similarity wins over the random-group control, use the full 103-video, 1,549-question LVBench set before drawing a conclusion. Report paired accuracy, both flip counts, and a 95% video-bootstrap CI at matched bytes. If both grouping schedules similarly improve over B1, the evidence supports group scoring and leaves the timing advantage unestablished.

## Research-record check

`check_loop.py` exited 0 for the proposal. Relevant lines from its output:

```text
BLOCK direction '有界真实 KV 细节存储': 7 failed attempts in a row (ms-54, ovo-03, ovo-06, ovo-07, ovo-46, ovo-47, ovo-50); no new proposal at level <= 1; go to level 2 or close it in closed.md
BLOCK direction '写入侧：存储单位（按层按头留存）': 3 failed attempts in a row (ovo-56, ovo-65, ovo-66); no new proposal at level <= 2; go to level 3 or close it in closed.md
WARN 9/10 of the last attempts are level-1 component changes
proposal: direction 'per-head detail retention with temporal grouping', level 1, new evidence: given
WARN similarity 0.17  ledger ovo-115 (benchmark comparison): T001: full KV vs bounded retention by model size
```

The related direction blocks still matter even though the checker matches direction labels literally. Review the proposed fixed-trace diagnostic and timing comparison with the project humans before claiming an experiment ID or submitting jobs.

## CPU smoke result

Run `python3 -m scripts.smoke.kv_grouping_timing_trace`. The synthetic trace checks one layer and head with exact key identities and fixed capacity.

| Trace | Result |
|---|---|
| Two adjacent copies score 0.03 each against two 0.05 entries | Token ranking drops both copies. Pooled scoring keeps one representative at 0.06. A control with the same pair size and temporal distance paired to unrelated content keeps neither original copy. |
| Pressure keeps two copies while the exit schedule has already grouped them | With the same scores for the next chunk, the schedules keep the same entries once pressure triggers grouping. |
| A later query scores a new candidate while the old cache differs | The candidate receives 0.25 under pressure and about 0.333 after earlier replacement. It displaces the repeated object in the early arm. Exact-duplicate count weighting restores the pressure arm's decision in this trace. |

The first model diagnostic should calculate ordinary top-k and pooled top-k on the **same** sampled attention weights at selected eviction points, without feeding a changed cache back into the model. Record how many groups cross the cutoff and how many overlap annotated evidence. Then compare the actual timing arms in paired streams. This distinguishes score fragmentation from changes to later attention caused by earlier replacement. The CPU trace establishes that both effects can occur and supplies no estimate of their frequency on LVBench.

## Qwen2B shadow diagnostic

The diagnostic observes the packaged per-head B1 stream with twice the old capacity in the first three full-attention layers and zero old capacity in the last three. This is a self-paired diagnostic. Its capacity schedule and query RNG call pattern differ from the archived T001 implementation.

At the first eligible eviction and every 64th eligible eviction thereafter by default, compare the same candidates and later-use scores in the first full-attention layer and KV head zero. Match visual entries in the latest old chunk and the immediately preceding chunk by mutual nearest-neighbor cosine on their cached keys. These keys include RoPE. Use a 0.90 threshold for the first pass. Compare to random pairings that preserve the number of pairs, one-to-one matching, and chunk distance. Log pair count, pair overlap in the random control, how many pairs lost both members under normal ranking but survive pooled ranking, and the surviving representatives' chunk counts. Scores, slot limits, questions and live model attention are shared. The reported sample is limited to these observable candidates, times, layer and head.

The audit has a CPU test on synthetic tensors and an independent check with an attached observer on a six-layer synthetic stream. The latter checked unchanged KVs, retained IDs, budget and global RNG. The GPU smoke is still needed to exercise the actual Qwen2B kernels. From the branch checkout on a GPU node with the normal LVBench data and model, run:

```sh
export STREAMMEM_ROOT=/path/to/project-with-LVBench
export STREAMMEM_MODEL=/path/to/Qwen3.5-2B
python scripts/perhead_eval.py --modes B1 --smoke 2 --outdir results/smoke_grouping_baseline
python scripts/perhead_eval.py --modes B1 --smoke 2 --audit-retention-every 64 --outdir results/smoke_grouping_shadow
```

Use fresh output directories for these runs. Compare all question rows exactly and check that the audit produced at least one positive-capacity eviction sample. If the shortest video yields no samples, select a longer video for both runs with `--videos=<id>`. Only after equivalence should a pilot measure rescue frequency and representative/evidence overlap. Hold each question's archived evidence interval out of ranking and use it only for analysis after the stream.

## Google Cloud smoke result

On an A100 40 GB in `us-central1-b`, Qwen3.5-2B processed the same first 32 seconds of LVBench video `iA_69g87Ilw` twice, with and without the observer. The full-video attempt was stopped when the reference run's visual extraction proved too slow for a smoke. The prefix smoke used 2,048 entries per full-attention layer on average and a 256-entry recent window to reach eviction in a short stream. The two smoke questions were used only to check numerical equivalence.

- All four unrounded score vectors (two B1 and two shared-store reference vectors) matched bit for bit. The saved question rows, retained-entry counts and budget statistics also matched. Both runs peaked at 4.6 GB. They took 141.1 s and 142.3 s respectively after input prep. The CPU/GPU environment used torch 2.9.0 with CUDA 12.8, Transformers 5.5.4 and FlashAttention 2.8.3.
- The first head of layer 3 saw one eligible eviction, with 3,620 candidates for 3,584 slots. No pairs met the 0.90 threshold across its adjacent chunks.
- A separate branch-coverage smoke on the same prefix, with a 1,024-entry budget and 0.70 threshold, exercised real pairs in all 18 audited evictions. Across the sampled evictions there were 541 matched pair occurrences. Pooling rescued 11 pairs with similarity matching and 13 with the matched random control, where both entries in each rescued pair would have been dropped by individual ranking. These are counts from a single prefix at a reduced budget. They do not measure LVBench accuracy or establish a benefit from similarity or earlier grouping.

Raw per-video outputs, unrounded score hashes, run scripts, logs and summary JSONs are saved under `experiments/ovo_bench/results/smoke_grouping_gcp/`. The CPU and GPU checks establish observer equivalence for this smoke case. The timing comparison and full-video diagnostic remain separate experiments.

## QA pilot (ovo-134)

The question is whether using similarity to pool retention scores under memory pressure changes question accuracy relative to ordinary per-token ranking and locally matched random pooling. This tests the value of similarity-based pooling before varying its timing.

Run three arms per video on frozen Qwen3.5-2B. Use 2 fps, original end-of-video LVBench questions and answer order, an 8,192-entry average budget, and a 1,024-entry recent window. The baseline uses the packaged per-head stream with a fixed nominal budget schedule. The vision features and the same schedule are shared across arms. This is a paired baseline within this job and differs from the archived T001 execution path.

At each positive-capacity eviction, the similarity arm proposes disjoint mutual-nearest visual pairs over the two latest adjacent candidate chunks in each layer and KV head. The cutoff is 0.70 cosine on cached keys. This is an exploratory cutoff from the earlier branch-coverage smoke. The random arm matches the pair count and chunk distance against its own candidates at that eviction. The streams can diverge, so overall counts may differ. The arms keep exactly the baseline slot count. Use the higher-score real KV as the representative. Carry its pooled score forward only if its partner is actually evicted. The question pass uses the same attention and no count bias.

Use the three shortest complete LVBench videos by the original metadata (`iA_69g87Ilw`, `2sriHX3PbXw`, `gbDR39yIs3Y`). This is a runtime-bounded pilot. Keep per-video files, report correct answers and paired flips for all three arms, and report pair and changed-eviction counts. A one-prefix GPU smoke must exercise nonempty grouping and equal budgets before submitting the complete-video runs. Use the full benchmark before drawing an accuracy conclusion.

Results and limits are recorded in the [QA pilot report](../experiments/ovo_bench/reports/134_2026-11-17_grouped_retention_qa_pilot.md).
