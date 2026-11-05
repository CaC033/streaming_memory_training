#!/usr/bin/env python3
"""Detect research going in circles, from ledger.csv + closed.md (stdlib only, read-only).

Usage:
  python3 check_loop.py EXPERIMENTS_DIR [--proposal FILE] [--streak 3] [--recent 10] [--sim 0.10]

What it checks
  A. Run of failures. Attempts = ledger rows whose verdict is not diagnostic / infra / superseded.
     Failure = bar_met in (no, unclear); if the ledger has no bar_met column, verdict in (killed, negative).
     - whole ledger: the latest run of consecutive failed attempts;
     - per direction (needs the optional `direction` and `level` columns): latest run in that direction.
       Run >= --streak  => the direction is BLOCKED at every level <= the highest level in that run.
  B. Narrowing. Among the last --recent attempts: share of the most common direction, and share at level 1
     (component changes). Warns at >= 70 %.
  C. Proposal (optional). FILE is free text plus three optional lines:
        方向: <direction>      (or  direction: ...)
        层级: <1-4>            (or  level: ...)   1 component, 2 structure, 3 reframe, 4 phenomenon
        新证据: <what is new>  (or  new evidence: ...)
     FAIL if its direction+level is blocked by A.
     Similarity (TF-IDF cosine; English words + Chinese character bigrams) against every closed.md section (max over
     its sentences, each paired with the section title) and
     every ledger row (title + tests). Top 3 are always printed. A match >= --sim is a FAIL unless the file has a
     non-empty 新证据 line, then a warning. Default 0.10 was set on the InteractionMEM-TTT records
     (2026-10-27): paraphrases of closed or past items 0.12-0.35, unrelated proposals <= 0.06. Synonyms lower the score, so read
     the top 3 even when nothing is flagged.
Exit code 1 if anything is a FAIL (blocked direction, or an unexplained near-duplicate).
Optional ledger columns (appended after frozen_md5): direction, level, bar_met (yes / no / unclear).
"""
import csv, math, os, re, sys
from collections import Counter

def arg(name, default, cast=str):
    if name in sys.argv:
        return cast(sys.argv[sys.argv.index(name) + 1])
    return default

root = sys.argv[1]
STREAK = arg("--streak", 3, int); RECENT = arg("--recent", 10, int); SIM = arg("--sim", 0.10, float)
prop_path = arg("--proposal", None)
NOT_ATTEMPT = {"diagnostic", "infra", "superseded"}
rows = list(csv.DictReader(open(os.path.join(root, "ledger.csv"), encoding="utf-8")))
has_dir = rows and "direction" in rows[0] and "level" in rows[0]
has_bar = rows and "bar_met" in rows[0]
bad = 0

def failed(r):
    if has_bar and r.get("bar_met", "").strip():
        return r["bar_met"].strip().lower() in ("no", "unclear", "否", "未定")
    return r.get("verdict", "").strip() in ("killed", "negative")

def level(r):
    m = re.match(r"\s*(\d)", r.get("level", "") or "")
    return int(m.group(1)) if m else None

attempts = [r for r in rows if r.get("verdict", "").strip() not in NOT_ATTEMPT]
labelled = [r for r in attempts if has_bar and r.get("bar_met", "").strip()]
print(f"ledger rows {len(rows)}, attempts {len(attempts)}; columns direction/level: {'yes' if has_dir else 'no'}, "
      f"bar_met: {'yes' if has_bar else 'no (using verdict killed/negative)'}")

# A. whole-ledger run
run = []
for r in reversed(attempts):
    if not failed(r): break
    run.append(r["id"])
run.reverse()
tag = "WARN" if len(run) >= STREAK else "ok  "
print(f"{tag} latest run of failed attempts (whole ledger): {len(run)}  {', '.join(run)}")

# A. per direction
blocked = {}
if has_dir:
    by = {}
    for r in attempts:
        d = (r.get("direction") or "").strip()
        if d: by.setdefault(d, []).append(r)
    unl = sum(1 for r in attempts if not (r.get("direction") or "").strip())
    if unl: print(f"warn {unl} attempts have no direction label")
    for d, rs in by.items():
        k = []
        for r in reversed(rs):
            if not failed(r): break
            k.append(r)
        if len(k) >= STREAK:
            lv = max([level(r) or 1 for r in k])
            blocked[d] = lv
            print(f"BLOCK direction '{d}': {len(k)} failed attempts in a row ({', '.join(r['id'] for r in reversed(k))}); "
                  f"no new proposal at level <= {lv}; go to level {lv + 1} or close it in closed.md")
        else:
            print(f"ok   direction '{d}': latest failed run {len(k)}")

# B. narrowing
last = attempts[-RECENT:]
if has_dir and last:
    dc = Counter((r.get("direction") or "?").strip() for r in last).most_common(1)[0]
    if dc[1] / len(last) >= 0.7:
        print(f"WARN {dc[1]}/{len(last)} of the last attempts are in direction '{dc[0]}'")
    l1 = sum(1 for r in last if level(r) == 1)
    if l1 / len(last) >= 0.7:
        print(f"WARN {l1}/{len(last)} of the last attempts are level-1 component changes")

# C. proposal
if prop_path:
    text = open(prop_path, encoding="utf-8").read()
    def field(keys):
        for k in keys:
            m = re.search(rf"^\s*(?:[-*]\s*)?{k}\s*[:：]\s*(.*)$", text, re.M | re.I)
            if m: return m.group(1).strip()
        return ""
    pdir = field(["方向", "direction"]); plev = field(["层级", "level"]); pnew = field(["新证据", "new evidence"])
    pl = int(re.match(r"\d", plev).group()) if re.match(r"\d", plev) else None
    print(f"proposal: direction '{pdir or '?'}', level {pl or '?'}, new evidence: {'given' if pnew else 'none'}")
    if pdir in blocked and (pl is None or pl <= blocked[pdir]):
        bad += 1; print(f"FAIL proposal is in blocked direction '{pdir}' at level {pl or '?'} (needs level >= {blocked[pdir] + 1})")
    if has_dir and not pdir: print("warn proposal has no 方向 line; per-direction check skipped")

    def toks(s):
        s = s.lower(); out = re.findall(r"[a-z][a-z0-9\-]+", s)
        for run_ in re.findall(r"[\u4e00-\u9fff]+", s):
            out += [run_[i:i + 2] for i in range(len(run_) - 1)]
        return out
    docs = []
    cp = os.path.join(root, "closed.md")
    if os.path.exists(cp):
        for sec in re.split(r"^(?=## )", open(cp, encoding="utf-8").read(), flags=re.M):
            if sec.startswith("## "):
                title = sec.splitlines()[0][3:].strip()
                # long sections dilute cosine: score each sentence (with the section title) separately, keep the max
                for sent in re.split(r"[。；;\n]+", sec[len(sec.splitlines()[0]):]):
                    if len(sent.strip()) >= 6:
                        docs.append(("closed: " + title, title + " " + sent))
                docs.append(("closed: " + title, title))
    for r in rows:
        docs.append((f"ledger {r['id']} ({r.get('verdict','')}): {r.get('title','')[:60]}", r.get("title", "") + " " + r.get("tests", "")))
    tf = [Counter(toks(t)) for _, t in docs]
    df = Counter(w for c in tf for w in c)
    N = len(docs) + 1
    idf = lambda w: math.log((N + 1) / (df.get(w, 0) + 1)) + 1
    def vec(c): return {w: (1 + math.log(n)) * idf(w) for w, n in c.items()}
    def cos(a, b):
        num = sum(v * b.get(w, 0) for w, v in a.items())
        den = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
        return num / den if den else 0.0
    body = re.sub(r"^\s*(?:[-*]\s*)?(方向|层级|新证据|direction|level|new evidence)\s*[:：].*$", "", text, flags=re.M | re.I)
    pv = vec(Counter(toks(body)))
    best = {}
    for c, (name, _) in zip(tf, docs):
        best[name] = max(best.get(name, 0.0), cos(pv, vec(c)))
    sims = sorted(((v, k) for k, v in best.items()), reverse=True)[:3]
    for s, name in sims:
        flag = "    "
        if s >= SIM:
            if pnew: flag = "WARN"
            else: flag = "FAIL"; bad += 1
        print(f"{flag} similarity {s:.2f}  {name}")
    if sims and sims[0][0] >= SIM and not pnew:
        print("     near-duplicate of a past or closed item: add a 新证据 line naming what is new, or drop it")
sys.exit(1 if bad else 0)

