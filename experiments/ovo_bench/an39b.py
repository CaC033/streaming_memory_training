"""ovo-39 exploratory (zero GPU, after the main result): do the most-attended non-evidence seconds show the option the full KV picked?
For each difficulty-1 question: the 16-s high-res caption blocks covering the top-32 competitor seconds vs 32 random candidate seconds
(same pool, 20 draws). Hit = block caption contains >= 1 content word (>= 4 letters, not a stop word, not in the question) of an option."""
import sys, json, glob, re, numpy as np
D = sys.argv[1]; B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments'
Q = {x['id']: x for x in map(json.loads, open(f'{B}/ovo_bench/data/lvb_full_stream.jsonl'))}
STOP = set('this that with from what which when where there their they them then than have has had into onto over under about after before while does did done were been being your yours his her hers its our ours the and for are was not but who whom how why video man woman people person'.split())
words = lambda s: {w for w in re.findall(r'[a-z]{4,}', s.lower()) if w not in STOP}
rows = {}
for f in sorted(glob.glob(f'{D}/mask_p*.jsonl')):
    for l in open(f): r = json.loads(l); rows.setdefault(r['id'], r)
CAP = {}; out = []
for r in rows.values():
    if r['role'] != 'inrun_D1': continue
    x = Q[r['id']]; v = r['video']; CAP.setdefault(v, json.load(open(f'{B}/memory_splice/results/lvb_cap_hr/{v}.json'))); c = CAP[v]
    z = np.load(f'{D}/npz/{r["id"]}_mask.npz'); rank = z['rank']; nC = r['nC']; e0, e1 = r['evk']
    ch = np.arange(nC); cand = ch[(ch < e0 - 4) | (ch > e1 + 4)]; top = cand[np.argsort(-rank[cand], kind='stable')][:32]
    blk = np.full(nC, -1)
    for bi, (t0, t1) in enumerate(c['chunk_times']):
        blk[int(t0):min(nC, int(t1))] = bi
    qw = words(x['question']); ow = [words(o) - qw for o in x['options']]
    pick = int(np.argmax(r['lgF'])); gt = r['gt']; others = [j for j in range(4) if j not in (pick, gt)]
    def hits(sec):
        bs = sorted({int(blk[s]) for s in sec if blk[s] >= 0}); txt = [c['captions'][b] for b in bs]
        h = lambda j: np.mean([int(bool(ow[j] & words(t))) for t in txt]) if txt and ow[j] else np.nan
        return h(pick), h(gt), np.nanmean([h(j) for j in others]) if others else np.nan
    rg = np.random.default_rng(r['id']); rnd = np.nanmean([hits(rg.choice(cand, 32, replace=False)) for _ in range(20)], 0)
    out.append((r['video'], *hits(top), *rnd))
A = np.array([o[1:] for o in out], float); vids = np.array([o[0] for o in out]); ok = ~np.isnan(A).any(1); A, vids = A[ok], vids[ok]
names = ['top: picked', 'top: correct', 'top: other wrong', 'random: picked', 'random: correct', 'random: other wrong']
print('difficulty-1 questions with usable option words', len(A))
for j, n in enumerate(names): print('  %-20s caption-block hit rate %.3f' % (n, A[:, j].mean()))
def boot(v):
    u = np.unique(vids); ix = {w: np.where(vids == w)[0] for w in u}; rg = np.random.default_rng(0); o = []
    for _ in range(2000): s = np.concatenate([ix[w] for w in rg.choice(u, len(u))]); o.append(v[s].mean())
    return v.mean(), np.percentile(o, 2.5), np.percentile(o, 97.5)
for lab, v in [('(top picked - top correct)', A[:, 0] - A[:, 1]), ('(random picked - random correct)', A[:, 3] - A[:, 4]),
               ('difference of the two', (A[:, 0] - A[:, 1]) - (A[:, 3] - A[:, 4])), ('top picked - random picked', A[:, 0] - A[:, 3]),
               ('top picked - top other wrong', A[:, 0] - A[:, 2])]:
    print('  %-34s %.3f [%.3f, %.3f]' % ((lab,) + boot(v)))
