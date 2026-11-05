"""Pilot P1 step 1: per-session atomic fact extraction on LoCoMo with frozen Qwen3-8B.

Follows EXPERIMENT_PLAN.md (9e9a1e4) line 24/29: Qwen/Qwen3-8B, deterministic decoding,
thinking disabled, one fixed extraction prompt, atomic source-grounded records,
one deterministic JSON repair attempt then log-and-skip. Extraction of session t sees only
session t (causal). One SLURM array task = one conversation.
"""
import json, os, re, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = "/data/gpfs/projects/punim2888/InteractionMEM-TTT"
DATA = f"{ROOT}/data/locomo10.json"
OUT = f"{ROOT}/results/pilot_locomo/facts"
MODEL = "Qwen/Qwen3-8B"
BATCH = int(os.environ.get("EXTRACT_BATCH", "6"))
MAX_NEW = 8192

SYSTEM = """You extract atomic factual assertions from one session of a two-person conversation, for a long-term memory store.

Rules:
- Extract every assertion either speaker makes about themselves, the other speaker, or other people, events, plans, preferences, possessions, opinions, or experiences. Include small details (names, objects, places, dates, quantities). Skip pure greetings, thanks, and filler with no factual content.
- One record per atomic proposition. Each `text` must be self-contained: name the person (no pronouns like "I"/"you"/"he"), and resolve relative dates against the session date when the turn makes the date explicit (e.g. "yesterday" -> the day before the session date); otherwise keep the original wording.
- Preserve attribution: `speaker` is who said it. A suggestion or opinion from one speaker is not a fact about the other speaker.
- If a speaker shares an image, facts stated in the image caption may be used, attributed to the sharing speaker.
- `turn_ids` lists the bracketed IDs of the turn(s) that directly support the record. Use only IDs that appear in this session.
- `valid_from` / `valid_to` only when the text states an explicit validity period; otherwise null.
- Do not invent structured values. If subject/attribute/value cannot be resolved confidently, put the original wording in `value`.
- Keep each record under 60 words.

Output only a JSON array, no prose, no code fences. Each element:
{"text": str, "subject": str, "attribute": str, "value": str, "speaker": str, "turn_ids": [str], "valid_from": str|null, "valid_to": str|null}"""

REPAIR = "The text below was meant to be a JSON array of objects but does not parse. Output only the corrected, complete JSON array. Do not add or remove records.\n\n"


def sessions_of(conv):
    c = conv["conversation"]
    keys = sorted([k for k in c if re.fullmatch(r"session_\d+", k) and isinstance(c[k], list)],
                  key=lambda k: int(k.split("_")[1]))
    for k in keys:
        s = int(k.split("_")[1])
        yield s, c.get(f"{k}_date_time", ""), c[k], (c["speaker_a"], c["speaker_b"])


def render(s, date, turns, spk):
    lines = []
    for t in turns:
        line = f"[{t['dia_id']}] {t['speaker']}: {t.get('text', '')}"
        if t.get("blip_caption"):
            line += f" [shares image: {t['blip_caption']}]"
        lines.append(line)
    return f"Session {s}. Session date: {date}. Speakers: {spk[0]} and {spk[1]}.\n\n" + "\n".join(lines) + "\n\nReturn the JSON array now."


def parse(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S).strip()
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    i, j = txt.find("["), txt.rfind("]")
    if i < 0 or j < 0:
        raise ValueError("no array")
    out = json.loads(txt[i:j + 1])
    if not isinstance(out, list):
        raise ValueError("not a list")
    return out


def salvage(txt):
    """Recover complete records from a truncated (max-length) JSON array: cut at the last
    complete top-level object and close the array. Records after the cut are lost (logged)."""
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    i = txt.find("[")
    if i < 0:
        return []
    depth, in_str, esc, last = 0, False, False, -1
    for k, ch in enumerate(txt[i + 1:], start=i + 1):
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
            continue
        if ch == '"':
            in_str, esc = True, False
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                last = k
    if last < 0:
        return []
    try:
        out = json.loads(txt[i:last + 1] + "]")
    except Exception:
        return []
    # drop runaway repetition: keep first occurrence of each text
    seen, keep = set(), []
    for r in out:
        key = json.dumps(r, sort_keys=True) if not isinstance(r, dict) else str(r.get("text", "")).strip().lower()
        if key not in seen:
            seen.add(key); keep.append(r)
    return keep


def main():
    idx = int(os.environ.get("SLURM_ARRAY_TASK_ID", sys.argv[1] if len(sys.argv) > 1 else 0))
    data = json.load(open(DATA))
    conv = data[idx]
    cid = conv["sample_id"]
    out_path = f"{OUT}/facts_{cid}.jsonl"
    if os.path.exists(out_path):
        print("exists, skip", out_path); return
    os.makedirs(OUT, exist_ok=True)
    raw_path = f"{OUT}/raw_{cid}.jsonl"
    cache = {}
    if os.path.exists(raw_path):  # resume after preemption/timeout: reuse per-session raw outputs
        for l in open(raw_path):
            try:
                d = json.loads(l)
                if "nin" in d:
                    cache[d["session"]] = (d["raw"], d["nin"], d["nout"], d["trunc"])
            except Exception:
                pass

    M = {}

    def load():
        if not M:
            M["tok"] = AutoTokenizer.from_pretrained(MODEL); M["tok"].padding_side = "left"
            M["model"] = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                              attn_implementation="sdpa").eval()
        return M["tok"], M["model"]

    def gen(user_msgs):
        tok, model = load()
        prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for u in user_msgs]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None,
                               top_k=None, pad_token_id=tok.pad_token_id)
        res = []
        for k in range(len(prompts)):
            g = o[k, enc["input_ids"].shape[1]:]
            n = int((g != tok.pad_token_id).sum())
            res.append((tok.decode(g, skip_special_tokens=True), int(enc["attention_mask"][k].sum()), n, n >= MAX_NEW))
        return res

    sess = list(sessions_of(conv))
    raw = {i: cache[sess[i][0]] for i in range(len(sess)) if sess[i][0] in cache}
    print(f"{cid} resumed {len(raw)}/{len(sess)} sessions from cache", flush=True)
    order = sorted([i for i in range(len(sess)) if i not in raw], key=lambda i: len(sess[i][2]))
    t0 = time.time()
    for b in range(0, len(order), BATCH):
        ids = order[b:b + BATCH]
        with open(raw_path, "a") as f:
            for i, r in zip(ids, gen([render(*sess[i]) for i in ids])):
                raw[i] = r
                f.write(json.dumps({"session": sess[i][0], "raw": r[0], "nin": r[1], "nout": r[2], "trunc": r[3]}) + "\n")
        print(f"{cid} batch {b // BATCH} done {time.time() - t0:.0f}s", flush=True)

    facts = []
    log = {"conv": cid, "sessions": len(sess), "parse_fail": [], "repaired": [], "truncated": [], "salvaged": [],
           "in_tokens": 0, "out_tokens": 0, "dropped_turn_ids": 0, "ungrounded": 0}
    for i, (s, date, turns, spk) in enumerate(sess):
        txt, nin, nout, trunc = raw[i]
        log["in_tokens"] += nin; log["out_tokens"] += nout
        if trunc:
            log["truncated"].append(s)
        try:
            recs = parse(txt)
        except Exception:
          if trunc:
            recs = salvage(txt)
            (log["salvaged"] if recs else log["parse_fail"]).append(s)
          else:
            (rtxt, nin2, nout2, _), = gen([REPAIR + txt])
            log["in_tokens"] += nin2; log["out_tokens"] += nout2
            try:
                recs = parse(rtxt); log["repaired"].append(s)
            except Exception:
                log["parse_fail"].append(s); recs = []
        valid = {t["dia_id"] for t in turns}
        n = 0
        for r in recs:
            if not isinstance(r, dict) or not str(r.get("text", "")).strip():
                continue
            tids = [str(x) for x in (r.get("turn_ids") or [])]
            good = [x for x in tids if x in valid]
            log["dropped_turn_ids"] += len(tids) - len(good)
            if not good:
                log["ungrounded"] += 1
            n += 1
            facts.append({"fact_id": f"{cid}_s{s}_{n:03d}", "text": str(r.get("text")).strip(),
                          "subject": r.get("subject"), "attribute": r.get("attribute"), "value": r.get("value"),
                          "speaker": r.get("speaker"), "role": "participant", "session_id": s, "turn_ids": good,
                          "observed_at": date, "valid_from": r.get("valid_from"), "valid_to": r.get("valid_to")})
    log["n_facts"] = len(facts)
    log["wall_s"] = round(time.time() - t0)
    with open(out_path + ".tmp", "w") as f:
        for r in facts:
            f.write(json.dumps(r) + "\n")
    os.replace(out_path + ".tmp", out_path)
    json.dump(log, open(f"{OUT}/meta_{cid}.json", "w"), indent=1)
    print(json.dumps(log))


if __name__ == "__main__":
    main()
