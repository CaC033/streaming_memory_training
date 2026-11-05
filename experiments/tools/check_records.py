#!/usr/bin/env python3
"""Check a project's research records (stdlib only). Read-only.

Usage: python3 check_records.py EXPERIMENTS_DIR [--freeze]
  --freeze  fill empty frozen_md5 cells in ledger.csv for reports that exist (the only write it does).
Checks:
  1. size limits of the bounded files (DESIGN.md, SYNTHESIS.md, INDEX.md; STATE.md if present);
  2. ledger.csv header; every report_file exists; every */reports/*.md is in the ledger;
  3. frozen reports unchanged: md5 of the body before the first '## 更正' / '## Erratum' line equals frozen_md5;
  4. rows marked kept/positive that are partial-set or lack an own-vs-other content control;
  5. RUNNING.md: active rows older than 24 h, and files claimed by more than one active row.
Exit code 1 if any check fails.
"""
import csv, hashlib, os, re, sys, glob
LIMITS = {"DESIGN.md": 12000, "SYNTHESIS.md": 16000, "INDEX.md": 8000}
OPTIONAL_LIMITS = {"STATE.md": 4000}   # session handoff file (references/loop_guard.md)
LOOP_COLS = ["direction", "level", "bar_met"]   # optional ledger columns read by check_loop.py
HEADER = ["id","date","folder","report_file","title","tests","benchmark","n","full_set","main_result","control_other","verdict","notes","source","gpu_hours","frozen_md5"]
ERR = re.compile(r"^## (更正|Erratum)", re.M)
def body_md5(path):
    t = open(path, encoding="utf-8").read()
    m = ERR.search(t); t = t[:m.start()] if m else t
    return hashlib.md5(t.rstrip().encode("utf-8")).hexdigest()
root = sys.argv[1]; freeze = "--freeze" in sys.argv
bad = 0
def fail(msg):
    global bad; bad += 1; print("FAIL", msg)
for f, lim in LIMITS.items():
    p = os.path.join(root, f)
    if not os.path.exists(p): fail(f"{f} missing"); continue
    n = os.path.getsize(p)
    print(("ok  " if n <= lim else "FAIL"), f, n, "bytes (limit", lim, ")")
    if n > lim: bad += 1
for f, lim in OPTIONAL_LIMITS.items():
    p = os.path.join(root, f)
    if not os.path.exists(p): print("warn", f, "missing (session handoff file, see loop_guard.md)"); continue
    n = os.path.getsize(p)
    print(("ok  " if n <= lim else "FAIL"), f, n, "bytes (limit", lim, ")")
    if n > lim: bad += 1
lp = os.path.join(root, "ledger.csv")
if not os.path.exists(lp):
    fail("ledger.csv missing"); sys.exit(1)
rows = list(csv.DictReader(open(lp, encoding="utf-8")))
hdr = open(lp, encoding="utf-8").readline().strip().split(",")
if hdr not in (HEADER, HEADER + LOOP_COLS): fail(f"ledger header differs: {hdr}")
seen = set(); changed = False
for r in rows:
    rf = r.get("report_file", ""); p = os.path.join(root, rf); seen.add(os.path.normpath(rf))
    if not os.path.exists(p): fail(f"{r['id']}: report_file not found: {rf}"); continue
    if "/reports/" in rf:
        h = body_md5(p)
        if not r.get("frozen_md5"):
            if freeze: r["frozen_md5"] = h; changed = True
            else: print("warn", r["id"], "not frozen yet (run with --freeze)")
        elif r["frozen_md5"] != h:
            fail(f"{r['id']}: frozen report edited outside an erratum section: {rf}")
    if r.get("verdict") in ("kept", "positive"):
        if r.get("full_set", "").startswith("no"): print("warn", r["id"], "kept/positive on a partial set:", r.get("n"))
        if r.get("control_other") == "no": print("warn", r["id"], "kept/positive without own-vs-other content control")
for p in glob.glob(os.path.join(root, "*", "reports", "*.md")):
    rel = os.path.normpath(os.path.relpath(p, root))
    if rel not in seen and not os.path.basename(p).startswith("_"): fail(f"report not in ledger: {rel}")
if changed:
    with open(lp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=hdr, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print("froze", sum(1 for r in rows if r.get("frozen_md5")), "rows")
rp = os.path.join(root, "RUNNING.md")
if os.path.exists(rp):
    import datetime
    active = []
    for line in open(rp, encoding="utf-8"):
        cells = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(cells) < 6 or not re.match(r"20\d\d-\d\d-\d\d", cells[0]): continue
        if cells[5].startswith(("完成", "done")): continue
        active.append(cells)
        try:
            age = datetime.datetime.now() - datetime.datetime.strptime(cells[0][:16], "%Y-%m-%d %H:%M")
            if age.total_seconds() > 86400: print("warn RUNNING.md row older than 24 h still active:", cells[1], cells[2])
        except ValueError: print("warn RUNNING.md bad time:", cells[0])
    claimed = {}
    for c in active:
        for f in re.split(r"[,、，\s]+", c[3]):
            if f: claimed.setdefault(f, []).append(c[1])
    for f, who in claimed.items():
        if len(who) > 1: print("warn", f, "claimed by several active sessions:", ", ".join(who))
    print("RUNNING.md active rows:", len(active))
else:
    print("warn RUNNING.md missing")
print("rows", len(rows), "| failures", bad)
sys.exit(1 if bad else 0)

