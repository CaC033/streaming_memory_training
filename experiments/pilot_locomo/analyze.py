"""Pilot P1 step 2: does the 8,192 active budget bind on LoCoMo, and is there room for write-side scores?

(a)  serialized bank tokens (Qwen3-4B tokenizer) vs B_store=8192, per conversation and per session prefix,
     raw and after near-duplicate merging (proxy for MERGE).
(b)  share of facts sourced from an evidence turn (upper bound; turn-level gold evidence), and
     extraction coverage of evidence turns / questions.
(b') AUROC of write-time scores (recency, frequency, next-session recurrence = the plan's y, any-later
     recurrence, length) for predicting "fact is sourced from an evidence turn".
(c)  read side: rank bank by bge cosine(question, fact), pack 4,096 tokens, check whether all / any gold
     evidence turns are covered; banks = all facts, merged, and three 8,192-token retention rules.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer

ROOT = "/data/gpfs/projects/punim2888/InteractionMEM-TTT"
FACTS = f"{ROOT}/results/pilot_locomo/facts"
OUT = f"{ROOT}/results/pilot_locomo"
B_STORE, B_READ = 8192, 4096
DUP_COS, REC_COS = 0.92, 0.85
QPFX = "Represent this sentence for searching relevant passages: "

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
emb = SentenceTransformer("BAAI/bge-large-en-v1.5", device="cpu")
ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
data = {c["sample_id"]: c for c in json.load(open(f"{ROOT}/data/locomo10.json"))}


def ser_full(r):
    d = {k: r.get(k) for k in ["fact_id", "text", "subject", "attribute", "value", "speaker", "session_id",
                               "turn_ids", "observed_at", "valid_from", "valid_to"]}
    d.update(status="current", prev=None, next=None, confirmations=r.get("confirmations", 1),
             source_sessions=r.get("source_sessions", 1))
    return json.dumps(d, separators=(",", ":"), ensure_ascii=False)


def ser_min(r):
    return f"[{r['observed_at']}] {r['speaker']}: {r['text']} (src {','.join(r['turn_ids'])})"


def pack(order, cost, budget):
    used, sel = 0, []
    for i in order:
        if used + cost[i] <= budget:
            sel.append(i); used += cost[i]
    return sel


def qa_of(conv):
    out = []
    for q in conv["qa"]:
        if q.get("category") == 5:
            continue
        ev = [x for e in q.get("evidence", []) for x in re.split(r"[;,\s]+", e) if x]
        out.append(dict(cat=q["category"], q=q["question"], ev=ev))
    return out


conv_rows, q_rows, feat_rows, sess_rows = [], [], [], []
for path in sorted(glob.glob(f"{FACTS}/facts_*.jsonl")):
    cid = re.search(r"facts_(.*)\.jsonl", path).group(1)
    F = [json.loads(l) for l in open(path)]
    if not F:
        continue
    conv = data[cid]; QA = qa_of(conv)
    turns = {t["dia_id"]: t for k, v in conv["conversation"].items() if re.fullmatch(r"session_\d+", k) for t in v}
    raw_tok = sum(ntok(f"{t['speaker']}: {t.get('text', '')}") for t in turns.values())
    ev_turns = {e for q in QA for e in q["ev"] if e in turns}
    S = np.array([r["session_id"] for r in F]); spk = np.array([str(r.get("speaker", "")).strip().lower() for r in F])
    E = emb.encode([r["text"] for r in F], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    C = E @ E.T
    same = spk[:, None] == spk[None, :]

    # near-duplicate merge (arrival order; later duplicates merge into earliest kept record)
    rep = np.arange(len(F))
    for j in range(len(F)):
        prev = np.where((C[j, :j] >= DUP_COS) & same[j, :j] & (rep[:j] == np.arange(j)))[0]
        if len(prev):
            rep[j] = prev[0]
    M = {}
    for j, r in enumerate(F):
        k = rep[j]
        if k not in M:
            M[k] = dict(r, turn_ids=list(r["turn_ids"]), confirmations=1, sessions={r["session_id"]}, last=r["session_id"])
        else:
            m = M[k]; m["turn_ids"] = sorted(set(m["turn_ids"]) | set(r["turn_ids"])); m["confirmations"] += 1
            m["sessions"].add(r["session_id"]); m["last"] = max(m["last"], r["session_id"])
    for m in M.values():
        m["source_sessions"] = len(m.pop("sessions"))
    mkeys = list(M.keys()); MB = [M[k] for k in mkeys]

    cost_raw = np.array([ntok(ser_full(r)) for r in F])
    cost_min = np.array([ntok(ser_min(r)) for r in F])
    cost_txt = np.array([ntok(r["text"]) for r in F])
    cost_m = np.array([ntok(ser_full(r)) for r in MB])
    Sm = np.array([r["session_id"] for r in MB]); lastm = np.array([r["last"] for r in MB])

    nsess = int(S.max())
    first_bind = {}
    for s in range(1, nsess + 1):
        a, b = int(cost_raw[S <= s].sum()), int(cost_m[Sm <= s].sum())
        sess_rows.append(dict(conv=cid, session=s, bank_full_raw=a, bank_full_merged=b))
        for name, v in [("raw", a), ("merged", b)]:
            if v > B_STORE and name not in first_bind:
                first_bind[name] = s

    # (b) evidence
    is_ev = np.array([bool(set(r["turn_ids"]) & ev_turns) for r in F])
    covered_turns = {t for r in F for t in r["turn_ids"]}

    # (b') write-time features at end of history
    freq = ((C >= REC_COS) & same).sum(1)
    nxt = np.array([bool(((C[i] >= REC_COS) & same[i] & (S == S[i] + 1)).any()) for i in range(len(F))])
    later = np.array([bool(((C[i] >= REC_COS) & same[i] & (S > S[i])).any()) for i in range(len(F))])
    for i in range(len(F)):
        feat_rows.append(dict(conv=cid, is_ev=int(is_ev[i]), recency=S[i], frequency=freq[i], recur_next=int(nxt[i]),
                              recur_later=int(later[i]), length=cost_raw[i]))

    # (c) read side
    Em = E[mkeys]
    rng = np.random.default_rng(17)
    banks = {
        "all_raw": (np.arange(len(F)), E, cost_raw, F),
        "merged": (np.arange(len(MB)), Em, cost_m, MB),
        "recency_8192": (np.array(pack(np.lexsort((np.arange(len(MB)), -lastm)), cost_m, B_STORE)), Em, cost_m, MB),
        "frequency_8192": (np.array(pack(np.lexsort((-lastm, -np.array([r["confirmations"] for r in MB]))), cost_m, B_STORE)), Em, cost_m, MB),
        "random_8192": (np.array(pack(rng.permutation(len(MB)), cost_m, B_STORE)), Em, cost_m, MB),
    }
    Q = emb.encode([QPFX + q["q"] for q in QA], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    for qi, q in enumerate(QA):
        ev = set(e for e in q["ev"] if e in turns)
        row = dict(conv=cid, cat=q["cat"], n_ev=len(ev), extractable_all=int(bool(ev) and ev <= covered_turns),
                   extractable_any=int(bool(ev & covered_turns)))
        for name, (idx, EE, cost, recs) in banks.items():
            if len(idx) == 0:
                row[f"{name}_bank_all"] = row[f"{name}_read_all"] = row[f"{name}_read_any"] = 0; continue
            bank_turns = {t for i in idx for t in recs[i]["turn_ids"]}
            sims = EE[idx] @ Q[qi]
            sel = pack(list(idx[np.argsort(-sims)]), cost, B_READ)
            got = {t for i in sel for t in recs[i]["turn_ids"]}
            row[f"{name}_bank_all"] = int(bool(ev) and ev <= bank_turns)
            row[f"{name}_read_all"] = int(bool(ev) and ev <= got)
            row[f"{name}_read_any"] = int(bool(ev & got))
        q_rows.append(row)

    meta = json.load(open(f"{FACTS}/meta_{cid}.json")) if os.path.exists(f"{FACTS}/meta_{cid}.json") else {}
    conv_rows.append(dict(conv=cid, sessions=nsess, turns=len(turns), raw_dialogue_tokens=raw_tok, n_facts=len(F),
                          n_merged=len(MB), tok_text=int(cost_txt.sum()), tok_min=int(cost_min.sum()),
                          tok_full_raw=int(cost_raw.sum()), tok_full_merged=int(cost_m.sum()),
                          ratio_full_raw_to_budget=round(cost_raw.sum() / B_STORE, 2),
                          ratio_full_merged_to_budget=round(cost_m.sum() / B_STORE, 2),
                          first_session_over_budget_raw=first_bind.get("raw"),
                          first_session_over_budget_merged=first_bind.get("merged"),
                          frac_facts_from_evidence_turn=round(is_ev.mean(), 3),
                          frac_evidence_turns_extracted=round(len(ev_turns & covered_turns) / max(1, len(ev_turns)), 3),
                          parse_fail=len(meta.get("parse_fail", [])), truncated=len(meta.get("truncated", [])),
                          ungrounded=meta.get("ungrounded")))
    print("done", cid, len(F), flush=True)

PC = pd.DataFrame(conv_rows); PQ = pd.DataFrame(q_rows); FT = pd.DataFrame(feat_rows); PS = pd.DataFrame(sess_rows)
PC.to_csv(f"{OUT}/per_conv.csv", index=False); PQ.to_csv(f"{OUT}/per_question.csv", index=False)
FT.to_csv(f"{OUT}/fact_features.csv", index=False); PS.to_csv(f"{OUT}/per_session_bank.csv", index=False)

au = []
for f in ["recency", "frequency", "recur_next", "recur_later", "length"]:
    pooled = roc_auc_score(FT.is_ev, FT[f])
    per = [roc_auc_score(g.is_ev, g[f]) for _, g in FT.groupby("conv") if g.is_ev.nunique() == 2 and g[f].nunique() > 1]
    au.append(dict(feature=f, auroc_pooled=round(pooled, 3), auroc_conv_mean=round(float(np.mean(per)), 3) if per else None))
AU = pd.DataFrame(au); AU.to_csv(f"{OUT}/auroc.csv", index=False)

test = PQ[~PQ.conv.isin(["conv-26", "conv-30"])]
cols = [c for c in PQ.columns if c.endswith(("_bank_all", "_read_all", "_read_any"))] + ["extractable_all", "extractable_any"]
summary = dict(per_conv=PC.to_dict("records"), auroc=au,
               coverage_all_questions=PQ[cols].mean().round(3).to_dict(),
               coverage_test8_questions=test[cols].mean().round(3).to_dict(), n_questions=len(PQ), n_test=len(test))
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=1, default=str)
pd.set_option("display.width", 250)
print(PC.to_string(index=False)); print(AU.to_string(index=False)); print(PQ[cols].mean().round(3).to_string())
