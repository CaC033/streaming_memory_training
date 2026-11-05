"""ovo-34: turn per-window detections into counts and the text lines given to the model (pure python, fixed before the run)."""
import numpy as np, collections
THR = 0.5          # window is positive if P(yes) >= 0.5
GAP = 1            # positive windows separated by <= 1 negative window (2 s) are one occurrence
MAXLIST = 40       # at most 40 occurrence times are written out
def ordn(i):
    return f"{i}{'th' if 10 <= i % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(i % 10, 'th')}"
def occurrences(det, gap=GAP, thr=THR):
    """cross-time kinds: list of occurrence start times (s, window start + 1 = window centre)."""
    pos = [i for i, p in enumerate(det['val']) if p >= thr]; occ = []; last = None
    for i in pos:
        if last is None or i - last > gap + 1: occ.append(det['start'][i] + 1.0)
        last = i
    return occ
def same_moment_count(det):
    c = [v for v in det['val'] if v >= 1]
    if not c: return 0, 0, len(det['val'])
    cnt = collections.Counter(c); top = max(cnt.values()); m = max(v for v, n in cnt.items() if n == top)
    return m, cnt[m], len(det['val'])
def count_of(det):
    return same_moment_count(det)[0] if det['kind'] == 'count_same_moment' else len(occurrences(det))
def line_detected(det, X, times=None, total=None, sm=None):
    """(c) line from a detection row; (e) passes another question's times/total (already mapped into this clip) or sm tuple."""
    if det['kind'] == 'count_same_moment':
        m, k, n = sm if sm is not None else same_moment_count(det)
        return (f"Note: an automatic count of '{X}' in each 2-second part of this clip gave {m} most often "
                f"({k} of {n} parts).")
    occ = times if times is not None else occurrences(det); N = total if total is not None else len(occ)
    s = f"Note: an automatic check of every 2-second part of this clip for '{X}' found {N} occurrence{'s' if N != 1 else ''}"
    if N == 0: return s + "."
    lst = ', '.join(f"{ordn(i + 1)} at {int(round(t))} seconds" for i, t in enumerate(occ[:MAXLIST]))
    return s + ": " + lst + (", and more" if N > MAXLIST else "") + "."
def line_oracle(det, X, gt_num, a, b):
    if det['kind'] == 'ordinal_nth':
        return f"Note: the occurrence that the question asks about is at {int(a)}-{int(b)} seconds."
    if gt_num is None: return None
    if det['kind'] == 'count_same_moment':
        return f"Note: the correct number of '{X}' is {gt_num}."
    return f"Note: the correct number of occurrences of '{X}' in this clip is {gt_num}."
def mapped_donor(donor, a0, b0):
    """another question's detected occurrence positions, mapped proportionally into [a0, b0]."""
    if donor['kind'] == 'count_same_moment': return dict(sm=same_moment_count(donor))
    occ = occurrences(donor); L = max(1e-6, donor['b0'] - donor['a0'])
    return dict(times=[a0 + (t - donor['a0']) / L * (b0 - a0) for t in occ], total=len(occ))
def nearest_option(n, opt_nums):
    """(b): option whose number is closest to n; ties -> lower letter; None if options are not numbers."""
    if n is None or any(v is None for v in opt_nums): return None
    d = [abs(v - n) for v in opt_nums]; return int(np.argmin(d))
