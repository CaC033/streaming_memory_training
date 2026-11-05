#!/usr/bin/env python3
"""Shared analysis for multiple-choice memory experiments (numpy only).

Refuses to report a difference unless the comparison is on the COMPLETE question set, and marks a memory gain
as undecided ('未定') unless an own-vs-other content control is given.

Result format (one JSON per line, files results/<exp>/p*.jsonl): question rows have kind='q', uid, video, answer
('A'..), and res = {condition: [logit per option]}. Adapt load() for other formats.

Library:
    from evalkit import Run
    run = Run("results/lvb_rebuild", qset="lvb1114")      # qset file: data/qsets/<name>.json  {"uids": [...]}
    run.coverage()                                          # per-condition n / N
    run.diff("C fresh rebuild: 8192 embeddings + window", "A stored KV 8192 + window + carried state", "equal tokens")
    run.gain(method, base, own=..., other=..., need=0.03)   # memory gain with its content control
CLI:
    python3 evalkit.py results/lvb_rebuild --qset lvb1114 [--diff "A|||B" ...]
Bootstrap: resample videos with replacement (2000 draws); each comparison uses its own seed 0, so results do not
depend on call order. Paired difference = mean over questions of (a_correct - b_correct).
"""
import glob, json, os, sys
import numpy as np

QSET_DIR = os.environ.get("EVALKIT_QSETS", "data/qsets")

def load(path):
    rows = []
    for f in sorted(glob.glob(os.path.join(path, "p*.jsonl"))):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r.get("kind") == "q": rows.append(r)
    return rows

class Run:
    def __init__(self, path, qset, n_boot=2000):
        q = json.load(open(os.path.join(QSET_DIR, qset + ".json")))
        self.qset, self.expected = qset, [str(u) for u in q["uids"]]
        exp = set(self.expected)
        rows = {}
        for r in load(path):
            u = str(r["uid"])
            if u in exp: rows[u] = r          # later duplicates (resumed parts) override earlier ones
        self.rows, self.N, self.n_boot = rows, len(self.expected), n_boot
        self.conds = list(dict.fromkeys(k for r in rows.values() for k in r["res"]))
        self.path = path

    def _vec(self, cond):
        """Correctness per expected uid; nan where the question or the condition is missing."""
        out = np.full(self.N, np.nan)
        for i, u in enumerate(self.expected):
            r = self.rows.get(u)
            if r is not None and cond in r["res"]:
                lg = r["res"][cond]; out[i] = float(int(np.argmax(lg)) == "ABCDEFGH".index(r["answer"]))
        return out

    def coverage(self, show=True):
        cov = {c: int((~np.isnan(self._vec(c))).sum()) for c in self.conds}
        if show:
            print(f"{self.path}: {len(self.rows)}/{self.N} questions of {self.qset} present")
            for c, n in cov.items(): print(f"  {n:5d}/{self.N}  {c}")
        return cov

    def acc(self, cond):
        v = self._vec(cond); n = int((~np.isnan(v)).sum())
        if n < self.N: return f"未完成 {n}/{self.N}"
        return float(v.mean())

    def _ci(self, d):
        vids = np.array([str(self.rows[u]["video"]) for u in self.expected])
        uv = sorted(set(vids)); idx = {v: np.where(vids == v)[0] for v in uv}
        rng = np.random.default_rng(0)
        bs = [d[np.concatenate([idx[v] for v in rng.choice(uv, len(uv))])].mean() for _ in range(self.n_boot)]
        return np.percentile(bs, [2.5, 97.5])

    def diff(self, a, b, label=None, show=True):
        va, vb = self._vec(a), self._vec(b)
        na, nb = int((~np.isnan(va)).sum()), int((~np.isnan(vb)).sum())
        name = label or f"{a} - {b}"
        if na < self.N or nb < self.N:
            res = {"label": name, "status": "未完成", "n_a": na, "n_b": nb, "N": self.N}
            if show: print(f"{name}: 未完成（{na}/{self.N} 与 {nb}/{self.N} 题），不报差值")
            return res
        d = va - vb; lo, hi = self._ci(d)
        res = {"label": name, "status": "ok", "diff": float(d.mean()), "ci": [float(lo), float(hi)], "N": self.N,
               "a_only": int(((va == 1) & (vb == 0)).sum()), "b_only": int(((va == 0) & (vb == 1)).sum())}
        if show: print(f"{name}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  (n={self.N}; 只 a 对 {res['a_only']}，只 b 对 {res['b_only']})")
        return res

    def gain(self, method, base, own=None, other=None, need=0.03, label=None):
        """Gain of a memory component, reported together with its own-vs-other content control."""
        g = self.diff(method, base, label or f"{method} - {base}")
        if own is None or other is None:
            print("  -> 未定：没有\"自己 vs 别的视频\"对照，不能算作记忆内容的收益"); g["verdict"] = "未定（无对照）"; return g
        cc = self.diff(own, other, f"  对照 {own} - {other}")
        if cc["status"] != "ok" or g["status"] != "ok": g["verdict"] = "未完成"
        else: g["verdict"] = "内容对照通过" if cc["diff"] >= need and cc["ci"][0] > 0 else "内容对照未通过"
        print("  ->", g["verdict"]); g["control"] = cc; return g

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("path"); ap.add_argument("--qset", required=True)
    ap.add_argument("--diff", action="append", default=[], help='"cond A|||cond B"')
    a = ap.parse_args()
    run = Run(a.path, a.qset); run.coverage()
    for s in a.diff:
        x, y = s.split("|||"); run.diff(x.strip(), y.strip())
