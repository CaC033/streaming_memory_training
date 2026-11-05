#!/usr/bin/env python3
"""Split one long REPORT.md into one frozen file per experiment (stdlib only).

Usage: python3 split_report.py REPORT.md OUT_DIR [--level 2] [--dry-run]
- Each '## ' section becomes OUT_DIR/NN_<date>_<slug>.md (NN = order in the original).
- <date> is the first YYYY-MM-DD in the header (else the last date seen before it, else 'nodate').
- Text before the first section goes to OUT_DIR/00_preamble.md if non-empty.
- Prints a TSV manifest (file, date, bytes, header) to stdout; nothing is deleted or modified.
"""
import re, sys, os, argparse
ap = argparse.ArgumentParser(); ap.add_argument("report"); ap.add_argument("out")
ap.add_argument("--level", type=int, default=2); ap.add_argument("--dry-run", action="store_true")
a = ap.parse_args()
text = open(a.report, encoding="utf-8").read()
pat = re.compile(r"^" + "#" * a.level + r" (?!#)", re.M)
starts = [m.start() for m in pat.finditer(text)]
if not starts:
    sys.exit("no sections found")
os.makedirs(a.out, exist_ok=True) if not a.dry_run else None
def slug(h):
    h = re.sub(r"\(.*?\)|（.*?）", " ", h)
    w = re.findall(r"[A-Za-z0-9]+", h.lower())
    s = "_".join(w[:7]) or "section"
    return s[:60]
pre = text[:starts[0]].strip()
if pre and not a.dry_run:
    open(os.path.join(a.out, "00_preamble.md"), "w", encoding="utf-8").write(pre + "\n")
last_date = "nodate"; width = max(2, len(str(len(starts))))
for i, s in enumerate(starts):
    e = starts[i + 1] if i + 1 < len(starts) else len(text)
    body = text[s:e].rstrip() + "\n"
    header = body.split("\n", 1)[0].lstrip("#").strip()
    m = re.search(r"(20\d\d)-(\d\d)-(\d\d)", header)
    date = m.group(0) if m else last_date
    last_date = date
    name = f"{i + 1:0{width}d}_{date}_{slug(header)}.md"
    if not a.dry_run:
        open(os.path.join(a.out, name), "w", encoding="utf-8").write(body)
    print(f"{name}\t{date}\t{len(body.encode())}\t{header[:100]}")
