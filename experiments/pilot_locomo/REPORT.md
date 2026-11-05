# InteractionMEM-TTT — experiment report

## P1 · LoCoMo budget-binding and write-side headroom check (submitted 2026-10-13)

**Question.** Does the plan's 8,192-token active budget (EXPERIMENT_PLAN.md @ 9e9a1e4) bind on LoCoMo, and if it does, can any write-time score separate QA-evidence facts from the rest? If the budget does not bind and relevance-only reading already covers the evidence, retention/utility/TTT has no measurable headroom on LoCoMo.

**Setup.**
- Data: locomo10.json (snap-research/locomo main; sha256 prefix 79fa87e90f040813), all 10 conversations, cat 1–4 (1,540 QA).
- Extractor: Qwen/Qwen3-8B bf16, greedy, enable_thinking=False, per-session (causal), one fixed prompt (`experiments/pilot_locomo/extract.py`), one JSON repair attempt then skip. Turn IDs validated against the session.
- Token counting: Qwen3-4B tokenizer (plan line 236). Three serializations: text only; `[date] speaker: text (src ids)`; full JSON record with plan fields + version/status/count placeholders. Protection fields and supporting quotes are NOT included → full-record cost is a lower bound.
- Merge proxy: same speaker, bge-large-en-v1.5 cosine ≥ 0.92 merges into earliest record.
- (b′) features at end of history: recency (session), frequency (same-speaker cos ≥ 0.85 count), next-session recurrence (plan's y, cos ≥ 0.85 proxy for the matcher), any-later recurrence, length. Label = fact's source turn is a gold evidence turn (turn-level; upper bound).
- (c) read: bge cosine(question, fact), greedy pack 4,096 tokens; coverage = all / any gold evidence turns in selected records. Banks: all facts, merged, recency/frequency/random retention to 8,192.

**Jobs.** extract: deeplearn array 0–9 (1×A100 each). analyze: sapphire CPU, afterany on the array.



**Results (2026-10-13; jobs extract 32876756/32878417, salvage 32879059, analyze 32885612).**

(a) Bank size vs B_store=8,192 (Qwen3-4B tokenizer; per conversation, all sessions):

| conv | raw dialogue | text only | `[date] spk: text (src)` | full JSON record | full/8192 | first session > 8,192 (full) |
|---|---|---|---|---|---|---|
| conv-26 | 14,290 | 6,581 | 19,910 | 64,375 | 7.86 | 3 |
| conv-30 | 11,071 | 6,635 | 21,183 | 68,449 | 8.36 | 3 |
| conv-41 | 21,373 | 9,134 | 30,312 | 96,841 | 11.82 | 3 |
| conv-42 | 18,469 | 9,132 | 28,499 | 93,885 | 11.46 | 3 |
| conv-43 | 20,777 | 10,373 | 33,334 | 106,541 | 13.01 | 3 |
| conv-44 | 20,472 | 10,897 | 33,645 | 109,317 | 13.34 | 3 |
| conv-47 | 19,809 | 8,092 | 27,160 | 86,549 | 10.57 | 3 |
| conv-48 | 19,063 | 9,918 | 30,221 | 94,373 | 11.52 | 4 |
| conv-49 | 15,853 | 6,900 | 22,265 | 72,206 | 8.81 | 4 |
| conv-50 | 19,943 | 9,619 | 31,237 | 101,423 | 12.38 | 3 |

- Text-only bank = 0.41–0.60 × raw dialogue = 0.80–1.33 × budget (4/10 conversations fit: conv-26, conv-30, conv-47, conv-49). Full JSON record = 4.3–5.4 × raw dialogue = 7.9–13.3 × budget; budget binds from session 3–4. Near-duplicate merging (cos ≥ 0.92) removes only 5–12% of records.
- Facts: 6,882 total (496–830 per conversation); 24/272 sessions hit the 8,192-token generation cap and were salvaged (complete records before the cut kept).

(b) Facts sourced from a gold evidence turn: 26.7–50.4% per conversation (pooled 37.6%; turn-level upper bound). Evidence turns covered by ≥1 extracted fact: 83.9–99.2%; questions with all evidence extracted: 91.8%.

(b′) AUROC for "fact is from an evidence turn" (6,882 facts): recency 0.494; frequency 0.439; recur_next 0.489; recur_later 0.461; length 0.509. Leave-one-conversation-out logistic regression on all of them: 0.528 pooled (0.558 conversation mean). Frequency and recurrence are below 0.5: repeated facts are slightly *less* likely to be QA evidence.

(c) Fraction of 1,540 questions with all gold evidence turns covered (bank / 4,096-token read context, full-JSON costs, bge ranking):
- no eviction: bank 91.8%, read 72.5% (any evidence 84.9%); merged: read 73.6%
- retention to 8,192: recency 9.5% / 9.3%; frequency 13.2% / 12.5%; random 13.3% / 12.8%
- test-8 only, same order: no eviction read 73.1%; recency 8.7%; frequency 12.2%; random 12.2%

**Reading.** With full records the budget binds hard (keeps ~1/10 of records) and recency/frequency retention is no better than random; no write-time feature (including the plan's next-session recurrence label) separates evidence from non-evidence (AUROC ≤ 0.51 individually, 0.53 combined). With text-only records the bank is near the budget, so retention has little to decide. Either way the utility/TTT retention line has no exploitable signal on LoCoMo under this extractor.

**Caveats.** Single extraction prompt (written for this pilot; plan gives no prompt text) and it over-extracts (filler, first-person copies, valid_from filled with the session date). Recurrence/frequency use bge cosine ≥ 0.85 proxies, not the plan's frozen matcher. Evidence is turn-level, so (b) is an upper bound. Retention/read packing in (c) uses full-JSON costs only; text-only packing not run. r_θ itself was not trained; (b′) tests its inputs. No full-context or no-history QA baseline yet.
