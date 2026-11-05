import numpy as np
def boot_diff(a, b, vids, n=2000, seed=0):
    """paired difference in number-correct share (b - a), video-clustered bootstrap; returns (diff_pp, lo, hi, n_q, net_q)."""
    a = np.asarray(a, float); b = np.asarray(b, float); vids = np.asarray(vids)
    u = np.unique(vids); idx = {v: np.where(vids == v)[0] for v in u}; rng = np.random.default_rng(seed); d = b - a
    bs = []
    for _ in range(n):
        s = rng.choice(u, len(u)); ii = np.concatenate([idx[v] for v in s]); bs.append(d[ii].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi, len(d), int(d.sum())
def boot_net(a, b, vids, n=2000, seed=0):
    """net count of questions (b right - a right) and video-bootstrap CI on the count (scaled to the observed n)."""
    a = np.asarray(a, float); b = np.asarray(b, float); vids = np.asarray(vids); d = b - a
    u = np.unique(vids); idx = {v: np.where(vids == v)[0] for v in u}; rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        s = rng.choice(u, len(u)); ii = np.concatenate([idx[v] for v in s]); bs.append(d[ii].mean() * len(d))
    lo, hi = np.percentile(bs, [2.5, 97.5]); return int(d.sum()), lo, hi
def four(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    return dict(both=int((a & b).sum()), only_a=int((a & ~b).sum()), only_b=int((~a & b).sum()), neither=int((~a & ~b).sum()))
def fmt(d):
    return f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}] (n={d[3]}, 净 {d[4]:+d} 题)" + ("，暂定" if d[3] < 30 else "")
def fmt_net(t, n):
    return f"{t[0]:+d} 题 [{t[1]:+.1f}, {t[2]:+.1f}] (n={n})" + ("，暂定" if n < 30 else "")
