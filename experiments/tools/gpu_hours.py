#!/usr/bin/env python3
"""Fill the ledger's gpu_hours column from SLURM accounting (stdlib only; needs sacct).

Usage: python3 gpu_hours.py EXPERIMENTS_DIR [--write]
For each ledger row, collect 8-digit job ids named in its report (array ids include all tasks), sum
ElapsedRaw x allocated GPUs over those jobs, and print the result. With --write, fill only EMPTY gpu_hours cells.
Rows that share one report file (several experiments in one REPORT.md) get the total on the first row and
'计入 <id>' on the others. Format: 'X' or '≥ X（n 个作业）' when some ids were not found in sacct; 0 if no GPU.
"""
import csv, os, re, subprocess, sys
root = sys.argv[1]; write = "--write" in sys.argv
lp = os.path.join(root, "ledger.csv")
rows = list(csv.DictReader(open(lp, encoding="utf-8"))); H = list(rows[0].keys())
if "gpu_hours" not in H:
    H.insert(H.index("frozen_md5") if "frozen_md5" in H else len(H), "gpu_hours")
    for r in rows: r["gpu_hours"] = ""
ids_by_file = {}
for r in rows:
    f = r["report_file"]
    if f not in ids_by_file:
        t = open(os.path.join(root, f), encoding="utf-8").read()
        ids = set(re.findall(r"(?<!\d)(3\d{7})(?!\d)", t))
        for a, b in re.findall(r"(?<!\d)(3\d{7})\s*[-–—]\s*(\d{1,8})(?!\d)", t):   # 33516601-623, 33781190–33781199
            lo, hi = int(a), int(a[:8 - len(b)] + b) if len(b) < 8 else int(b)
            if 0 < hi - lo < 200: ids.update(str(x) for x in range(lo, hi + 1))
        ids_by_file[f] = ids
allids = sorted(set().union(*ids_by_file.values()))
acct = {}
for i in range(0, len(allids), 150):
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-j", ",".join(allids[i:i + 150]), "--format=JobIDRaw,JobID,ElapsedRaw,AllocTRES"],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        raw, jid, el, tres = (line.split("|") + ["", "", "", ""])[:4]
        g = re.search(r"gres/gpu(?::[^=,]+)?=(\d+)", tres); ng = int(g.group(1)) if g else 0
        base = jid.split("_")[0]
        acct.setdefault(base, 0.0); acct[base] += int(el or 0) * ng / 3600.0
        if raw != base: acct.setdefault(raw, 0.0)
first = {}
for r in rows:
    f = r["report_file"]; ids = ids_by_file[f]
    if f in first:
        val = f"计入 {first[f]}"
    else:
        first[f] = r["id"]
        found = [i for i in ids if i in acct]; miss = len(ids) - len(found)
        tot = sum(acct[i] for i in found)
        val = (f"{tot:.1f}" if not miss else f"≥ {tot:.1f}（{len(found)}/{len(ids)} 个作业）") if ids else "未列作业号"
    print(r["id"], val)
    if write and not r.get("gpu_hours"): r["gpu_hours"] = val
if write:
    with open(lp, "w", encoding="utf-8", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=H, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    print("written")
