
"""shared helpers for ovo-29/30/32 analyses (reads results/r29/att/<v>.npz from extract_r29.py)."""
import numpy as np, json
from scipy.stats import rankdata, spearmanr
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
VIDS = ['f8DKD78BrQA', 'oZEVgDXJwCc', 'S8vPx-u9p_A', 'ihfjEFGdZdc', 'k2FIFQIYBvA']
QJ = {}
for l in open(f'{B}/data/lvb_full_stream.jsonl'):
    x = json.loads(l); QJ[(x['video_rel'], x['id'])] = x
def span(v, qid):
    x = QJ[(v, int(qid))]
    if x.get('ev_a') is None or x.get('ev_b') is None: return None
    a, b = sorted([float(x['ev_a']), float(x['ev_b'])]); return a, b
def inspan(chk, ab): a, b = ab; return (chk >= a - 1e-6) & (chk <= b + 1e-6)      # = analyze_r26.py rule (chunk k = second k)
def load(v):
    z = np.load(f'{B}/results/r29/att/{v}.npz'); return {k: z[k] for k in z.files}
def auroc(s, y):
    y = y.astype(bool); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
def boot(fn, vids, nb=2000, seed=0):
    """fn(list_of_videos) -> scalar; percentile CI over 2000 video resamples (with replacement)."""
    rng = np.random.default_rng(seed); est = fn(list(vids)); bs = []
    for _ in range(nb):
        s = list(rng.choice(vids, len(vids)))
        try: val = fn(s)
        except (ZeroDivisionError, ValueError): val = np.nan
        bs.append(val)
    bs = np.array(bs, float); return est, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)
def fmt(t, p=3): return f'{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]'

