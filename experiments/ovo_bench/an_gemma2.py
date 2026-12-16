"""an_gemma2.py - analysis for gemma-2 (gemma2.py outputs; also reads gemma1.py outputs). CPU only.
Usage: python an_gemma2.py <results dir> [reference read, default ours]
Per read: accuracy in the original option order, mean accuracy of the cyclic orders, order-averaged accuracy (letter scores averaged over the
orders before the argmax; analysis only), share of first-option answers. Paired differences read minus reference: original order and mean of
orders, 95% video-level bootstrap (10,000 draws, seed 0), questions flipped each way (original order). Per stream: seconds, stored-token age."""
import sys, json, glob, os, numpy as np
D = sys.argv[1]; REF = sys.argv[2] if len(sys.argv) > 2 else "ours"
Q = []; V = []
for f in sorted(glob.glob(f"{D}/*.jsonl")):
    for l in open(f):
        r = json.loads(l); (Q if r["kind"] == "q" else V).append(r)
names = sorted({k.split("@")[0] for q in Q for k in q["lg"]}); vids = sorted({q["video"] for q in Q}); vi = np.array([vids.index(q["video"]) for q in Q])
print(f"dir {D}: {len(V)} videos, {len(Q)} questions, reads: {names}")
def per(name):
    o0 = np.full(len(Q), np.nan); m4 = np.full(len(Q), np.nan); oa = np.full(len(Q), np.nan); fa = np.full(len(Q), np.nan)
    for i, q in enumerate(Q):
        ks = [k for k in range(4) if f"{name}@o{k}" in q["lg"]]; n = q["n"]; g = q["gt"]
        if not ks: continue
        c = [int(np.argmax(q["lg"][f"{name}@o{k}"])) == (g - k) % n for k in ks]
        if 0 in ks: o0[i] = c[0]; fa[i] = int(np.argmax(q["lg"][f"{name}@o0"])) == 0
        m4[i] = np.mean(c); s = np.zeros(n)
        for k in ks: s += np.roll(np.array(q["lg"][f"{name}@o{k}"]), k)   # displayed position p shows option (p + k) % n
        oa[i] = int(np.argmax(s)) == g
    return o0, m4, oa, fa
P = {nm: per(nm) for nm in names}
rng = np.random.default_rng(0); nv = len(vids); IDX = rng.integers(0, nv, size=(10000, nv))
def ci(x):
    ok = ~np.isnan(x); s = np.bincount(vi[ok], weights=x[ok], minlength=nv); n = np.bincount(vi[ok], minlength=nv).astype(float)
    b = s[IDX].sum(1) / np.maximum(n[IDX].sum(1), 1); return 100 * np.nanmean(x), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5), int(ok.sum())
print("truth is the first option: %.1f%%" % (100 * np.mean([q["gt"] == 0 for q in Q])))
print("\n%-14s %5s %6s %6s %6s %6s" % ("read", "n", "orig", "mean4", "ordavg", "first%"))
for nm in names:
    o0, m4, oa, fa = P[nm]; print("%-14s %5d %6.1f %6.1f %6.1f %6.1f" % (nm, int((~np.isnan(o0)).sum()), 100 * np.nanmean(o0), 100 * np.nanmean(m4), 100 * np.nanmean(oa), 100 * np.nanmean(fa)))
if REF in P:
    print(f"\npaired difference: read minus {REF} (points, 95% video-level bootstrap); flips = read right & {REF} wrong / read wrong & {REF} right (original order)")
    for nm in names:
        if nm == REF: continue
        d0 = P[nm][0] - P[REF][0]; d4 = P[nm][1] - P[REF][1]; a = ci(d0); b = ci(d4)
        up = int(np.nansum((P[nm][0] == 1) & (P[REF][0] == 0))); dn = int(np.nansum((P[nm][0] == 0) & (P[REF][0] == 1)))
        print("%-14s n %5d  orig %+6.1f [%+5.1f, %+5.1f]  mean4 %+6.1f [%+5.1f, %+5.1f]  flips +%d / -%d" % (nm, a[3], a[0], a[1], a[2], b[0], b[1], b[2], up, dn))
print("\nper stream: total seconds, GPU-h")
for s in sorted({k for v in V for k in v["sec"]}):
    t = sum(v["sec"].get(s, 0) for v in V); print("  %-18s %9.0f s  %6.2f h" % (s, t, t / 3600))
tt = sum(v["total"] for v in V); print("  %-18s %9.0f s  %6.2f h; peak GB max %s" % ("total", tt, tt / 3600, max(v["gb_peak"] for v in V)))
print("stored-token age at the end: median over videos of the per-layer median age in frames (video length median %.0f frames)" % np.median([v["nF"] for v in V]))
for s in sorted({k for v in V for k in v["stats"]}):
    am = [v["stats"][s].get("age_med") for v in V if s in v["stats"]]; am = [[np.nan if y is None else y for y in x] for x in am if x and any(y is not None for y in x)]
    if am: print("  %-8s %s" % (s, np.round(np.nanmedian(np.array(am, dtype=float), 0), 0).tolist()))
if any("donor" in v for v in V):
    dn = [v.get("donor") for v in V]; print("other-video donors: %d with a donor, %d without, %d self" % (sum(d is not None for d in dn), sum(d is None for d in dn), sum(d == v["video"] for d, v in zip(dn, V))))
