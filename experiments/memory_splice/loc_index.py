"""Localisation step 0, part 1 (CPU): untrained hidden-state mean index on LVBench, the 974 questions of lvb_fact.
Score of chunk = cosine(question-text mean hidden state, chunk mean (or max over frame pairs) visual hidden state) per layer.
Candidates = chunks evicted by question time (questions at video end). Evidence = chunks overlapping [a, b]. Output: ranks of evidence chunks."""
import torch, json, glob, numpy as np, torch.nn.functional as F
U = {}
for f in glob.glob('results/lvb_fact/p*.jsonl'):
    for l in open(f):
        r = json.loads(l)
        if r.get('kind') == 'q': U[r['uid']] = r
qb = torch.load('results/lab2/qbank.pt')
NAMES = ['L3', 'L7', 'L11', 'L15', 'L19', 'L23', 'L27', 'L31', 'L8']   # FULL-layer inputs then L8 (lab2_cache LAYS)
fo = open('results/loc/index_ranks.jsonl', 'w'); n = 0
for f in sorted(glob.glob('results/lab2/lvb_p*.pt')):
    for rec in torch.load(f):
        ct = rec['chunk_times']; cand = list(rec['evicted'])
        Fm = torch.stack([rec['feats'][k].float().mean(1) for k in cand], 1)          # [9, nc, 4096]
        Fx = [rec['feats'][k].float() for k in cand]                                   # each [9, nfp, 4096]
        for x in rec['questions']:
            if x['uid'] not in U: continue
            ev = [i for i, k in enumerate(cand) if ct[k][0] < x['b'] + 1 and ct[k][1] > x['a']]
            if not ev: continue
            q = qb[x['question']].float()                                              # [9, 4096]
            out = dict(uid=x['uid'], video=rec['video'], n_cand=len(cand), n_ev=len(ev), contig=cand == list(range(len(cand))), ranks={})
            for li, nm in enumerate(NAMES):
                for mode in ['mean', 'max']:
                    if mode == 'mean': s = F.cosine_similarity(Fm[li], q[li][None], -1)
                    else: s = torch.stack([F.cosine_similarity(z[li], q[li][None], -1).max() for z in Fx])
                    order = torch.argsort(-s).tolist(); rk = {c: i for i, c in enumerate(order)}
                    out['ranks'][f'{nm} {mode}'] = sorted(rk[e] for e in ev)
            rnd = np.random.default_rng(int(x['uid']) if str(x['uid']).isdigit() else 0).permutation(len(cand)).tolist()
            out['ranks']['random'] = sorted(rnd.index(e) for e in ev)
            fo.write(json.dumps(out) + '\n'); n += 1
    print(f, n, flush=True)
print('ALL_DONE', n)
