# Per-question answers behind the paper tables

One CSV per experiment: `rNNN/answers_<benchmark>.csv`. One row per question.

| Column | Meaning |
|---|---|
| `question_id`, `video`, `task` (`track` for OVO-Bench / Video-MME) | as in the benchmark |
| `correct` | ground-truth option letter |
| `<method>` | option the model chose, original option order (the order used in all tables) |
| `<method> [shift k]` | option chosen when the options were shown cyclically shifted by k (k = 1-3), given as the original letter; used only for the "averaged over four option orders" numbers in the text |

Only the chosen option is stored, no scores. Accuracy of a column = share of rows where it equals `correct`.

## Which model and which paper row

All 2B rows use frozen **Qwen3.5-2B**; `r70` uses frozen **Qwen3.5-9B**. Memory budget M = 8,192 entries per full-attention layer on
average unless the column says otherwise. LVBench and Video-MME questions are asked at the end of the video; OVO-Bench questions at
their own time in the stream.

| File | Model | Benchmark | Paper table | Columns (= paper row names) |
|---|---|---|---|---|
| `r150/answers_lvb.csv` | 2B | LVBench, 1,549 q | Tab. main (LVBench: Recent, Random, Ours (store)); Tab. ablation | Ours (store), Recent, Random, All six layers, Last three layers, + Score bias at read, No video |
| `r151/answers_lvb.csv` | 2B | LVBench | Tab. main (Ours (store + segments)); Tab. segments | Store only, Ours (store + segments), g=0.1, g=0.4, w/o LoRA, each also with the other video's segments |
| `r152/answers_ovo.csv` | 2B | OVO-Bench backward + real-time, 1,468 q | Tab. main (OVO-Bench: Full KV, Ours (store), Ours (store + segments)) | Full KV, Ours (store), Ours (store + segments) |
| `r154/answers_ovo.csv` | 2B | OVO-Bench | Tab. main (OVO-Bench: Recent, Random) | Recent, Random |
| `r153/answers_vmme.csv` | 2B | Video-MME, no subtitles, 2,700 q | Tab. main (Video-MME); Tab. vmme | Full KV, Ours (store), Ours (store + segments), Recent, Random |
| `r160/answers_vmme.csv` | 2B | Video-MME | Tab. main (DeltaS (2B), Video-MME); Tab. vmme | DeltaS (2B) |
| `r155/answers_lvb.csv` | 2B | LVBench | Tab. ablation | Unfrozen score, Unfrozen, decayed, Shared within layer, All six layers, w/o early-layer read, w/o late-layer read |
| `r156/answers_lvb.csv` | 2B | LVBench | Tab. main (DeltaS (2B)); Tab. ablation (DeltaS score) | DeltaS (2B), DeltaS score |
| `r157/answers_lvb.csv` | 2B | LVBench | Tab. ablation | Shared across layers |
| `r158/answers_lvb.csv` | 2B | LVBench | Tab. ablation (bottom block) | M=4096, M=4096, shared across layers, M=2048, M=2048, shared across layers |
| `r159/answers_lvb.csv` | 2B | LVBench | Tab. ablation (bottom block) | M=4096, late share unused |
| `r70/answers_v.csv` | 9B | LVBench | Tab. 9b_budget | Even split, First four, 1x, First four, 2x (original option order only) |
| `size_9b/answers_lvb.csv` | 9B | LVBench, 1,533 q (the longest video's 16 q are missing from the Full KV run) | Tab. size, 9B row | Full KV, Ours (store) (= `r70` First four, 2x) |
| `r145/answers_single_segment_lvb.csv` | 2B | LVBench development subset, 314 q / 20 videos | § segments, "The content is readable in isolation" (39.2 / 25.8 / 27.4%) | This video's evidence segment, Other video's segment, Question only |
| `r145/answers_single_segment_val.csv` | 2B | VideoMarathon validation, 209 q | same paragraph (81.3 / 63.6 / 56.5%) | same columns |
| `r149/answers_lvb.csv` | 2B | LVBench | § Option preference, "a second run of the LVBench reads" (44.8 / 51.2 / 51.5%) | Store only, Ours (store + segments), with the other video's segments |
| `r108/correct_cosine_lvb.csv` | WeMM-Embedding-2B only, no language model | LVBench development subset, 314 q | § What the section stores (58.0 / 25.2 / 51.3%) | 1 = correct option ranked first by cosine, 0 = not; the file has no chosen letter, only right/wrong |

Each ablation file also has an `Ours (store)` column (and most a `No video` column): the same method run again in that job, so the ablation
row can be compared on the same GPU. These reruns score 44.4-44.6% because of GPU numeric noise; the paper's 44.6% is `r150`. Where a
row name appears in two files, the paper number comes from the file listed for it above (e.g. All six layers 43.6% = `r150`,
M=4096 44.2% = `r158`).

Columns marked "(not in paper)" are extra runs kept for completeness: `r151` Earlier write path (older projector + adapters),
`r152` Store with segment bytes removed, `r70` Old store A (the earlier 9B store; it sets the per-step entry counts of the other rows).

LVBench Full KV for 0.8B / 2B / 4B (Tab. size) was run on another cluster and is not included.

## What the methods are

| Name | Definition |
|---|---|
| Ours (store) | Later-use memory: when an entry leaves the 1,024-token recent window it gets a frozen score (attention it received from later chunks); each KV head keeps its top-scoring entries. Long-term entries only in full-attention layers 3/7/11 at 2x; layers 15/19/23 keep prompt + recent window. On Video-MME this is the full system's store with the segment bytes removed (Tab. main note b). |
| Recent | Same layout, keeps the newest entries |
| Random | Same layout, keeps entries by a random number drawn when they leave the window |
| Full KV | Keeps every token, no budget (reference) |
| DeltaS (2B) | Our implementation of DeltaS on 2B: chunk score from the change of the linear-attention state, four time buckets, all six layers at equal budget |
| DeltaS score | DeltaS score inside our layout |
| Ours (store + segments) | Ours plus a segment section in the same bytes: one summary per 30 s of video written by the stage-1 projector and stage-2 LoRA, read with gate g = 0.2 |
| Store only | The store that gives up the segment section's bytes, read without it |
| g=0.1 / g=0.4 | Segment gate changed |
| w/o LoRA | Segment write with the projector only |
| ... other video's segments | The next video's segment vectors written into the same slots (content control) |
| All six layers | Long-term entries in all six full-attention layers at 1x |
| w/o early- / late-layer read | All six layers, stored entries hidden from the question in layers 3/7/11 / 15/19/23 |
| Last three layers | Long-term entries only in layers 15/19/23 at 2x |
| Unfrozen score | Score keeps accumulating while the entry is cached, ranked by score / age |
| Unfrozen, decayed | Same, with a 300-s half-life |
| Shared within layer | The two KV heads of a layer share one selection |
| Shared across layers | One selection shared by all six store units |
| + Score bias at read | Retention score also added as an attention bias at read time |
| No video | Question only, no video in memory |
| M=4096 / M=2048 | Ours at half / quarter budget |
| late share unused | Layers 3/7/11 at 1x, the late layers' share not moved there |
| This video's evidence segment (r145) | Single-segment read: only the question's evidence segments are written (stage-1 projector + stage-2 LoRA) and the question reads only them |
| Other video's segment (r145) | Same read with as many consecutive segments of another video (`other_video` column) |
| Question only (r145) | Same prompt with no segments |
| Even split / First four, 1x / First four, 2x (9B) | Long-term entries in all eight full-attention layers / only the first four at the same per-layer size (0.56 of the bytes) / only the first four at 2x (same bytes) |

Scripts: `experiments/ovo_bench/m<NNN>.py`; reports: `experiments/ovo_bench/reports/<NNN>_*.md`; analysis outputs: `rNNN/an*_out.md`.
