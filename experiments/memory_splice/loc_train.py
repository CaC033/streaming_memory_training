"""Localisation step 1: train a streaming index on cached chunk hidden states (lab2 cache) with same-video negatives, 2 folds by video
(results/lab3_folds.json). Chunk key = V x (x = L2-normalised mean and max over frame pairs at layer inputs 8, 23, 27, 31; computed while streaming).
Question key = U q (q = question-text means at the same layers, qbank). Score = b0 * cos_L31mean + <Uq, Vx>, V zero-init (starts at the untrained index).
Variants: 'evidence' (multi-positive InfoNCE on annotated evidence chunks), 'probe' (KL to softmax of the yes/no probe log-odds), 'both'.
Pre-registered config (no tuning on test fold): rank 64, AdamW lr 1e-3 wd 1e-2, 30 epochs, input dropout 0.1, b0 init 20.
Evaluation on the held-out fold, the 974 lvb_fact questions, candidates = evicted chunks. Pre-registered bar: hit@3 >= 0.29."""
import torch, json, glob, os, numpy as np, torch.nn.functional as F
torch.manual_seed(0); torch.set_num_threads(8)
LI = [8, 5, 6, 7]; NAMES = ['L8', 'L23', 'L27', 'L31']
FP = 'results/loc/feat.pt'
if not os.path.exists(FP):
    qb = torch.load('results/lab2/qbank.pt'); V = {}
    for f in sorted(glob.glob('results/lab2/lvb_p*.pt')):
        for rec in torch.load(f):
            cand = list(rec['evicted']); ct = rec['chunk_times']
            X = torch.stack([torch.cat([F.normalize(rec['feats'][k][LI].float().mean(1), dim=-1), F.normalize(rec['feats'][k][LI].float().max(1).values, dim=-1)]) for k in cand]).half()
            qs = []
            for x in rec['questions']:
                ev = [i for i, k in enumerate(cand) if ct[k][0] < x['b'] + 1 and ct[k][1] > x['a']]
                if ev: qs.append(dict(uid=x['uid'], ev=ev, q=F.normalize(qb[x['question']][LI].float(), dim=-1).half()))
            V[rec['video']] = dict(X=X, qs=qs)
        print(f, len(V), flush=True)
    torch.save(V, FP)
V = torch.load(FP)
U974 = {json.loads(l)['uid'] for f in glob.glob('results/lvb_fact/p*.jsonl') for l in open(f) if json.loads(l).get('kind') == 'q'}
PRB = {}
for f in glob.glob('results/loc/probe/p*.jsonl'):
    for l in open(f):
        r = json.loads(l); PRB[r['uid']] = torch.tensor(r['score'])
folds = json.load(open('results/lab3_folds.json'))['folds']
class Idx(torch.nn.Module):
    def __init__(s, r=64):
        super().__init__(); s.U = torch.nn.Linear(4 * 4096, r, bias=False); s.V = torch.nn.Linear(8 * 4096, r, bias=False)
        torch.nn.init.normal_(s.U.weight, std=0.01); torch.nn.init.zeros_(s.V.weight); s.b0 = torch.nn.Parameter(torch.tensor(20.0)); s.dp = torch.nn.Dropout(0.1)
    def forward(s, X, q):   # X [n, 8, 4096], q [4, 4096]
        base = X[:, 3] @ q[3]                                   # cosine at L31 mean (both normalised)
        return s.b0 * base + s.V(s.dp(X.flatten(1))) @ s.U(q.flatten())
def loss_fn(var, s, ev, uid):
    ls = []
    if var in ('evidence', 'both'):
        ls.append(-(torch.logsumexp(s[ev], 0) - torch.logsumexp(s, 0)))
    if var in ('probe', 'both') and uid in PRB:
        t = F.softmax(PRB[uid][:len(s)].float(), 0); ls.append(F.kl_div(F.log_softmax(s, 0), t, reduction='sum'))
    return sum(ls) if ls else None
out = {}
for var in ['evidence', 'probe', 'both']:
    for fi in range(2):
        test = set(folds[fi]); train = [v for v in V if v not in test]
        m = Idx(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        items = [(v, j) for v in train for j in range(len(V[v]['qs']))]
        for ep in range(30):
            m.train(); perm = np.random.default_rng(ep).permutation(len(items)); tot = 0; nn_ = 0
            for i in perm:
                v, j = items[i]; x = V[v]['qs'][j]; X = V[v]['X'].float(); s = m(X, x['q'].float())
                l = loss_fn(var, s, x['ev'], x['uid'])
                if l is None: continue
                opt.zero_grad(); l.backward(); opt.step(); tot += float(l); nn_ += 1
            if ep % 10 == 9: print(var, 'fold', fi, 'ep', ep, 'loss', round(tot / max(nn_, 1), 3), flush=True)
        m.eval()
        with torch.no_grad():
            for v in test:
                if v not in V: continue
                X = V[v]['X'].float()
                for x in V[v]['qs']:
                    if x['uid'] not in U974: continue
                    s = m(X, x['q'].float()); order = torch.argsort(-s).tolist(); rk = {c: i for i, c in enumerate(order)}
                    out.setdefault(x['uid'], {})[f'trained index ({var})'] = sorted(rk[e] for e in x['ev'])
with open('results/loc/trained_ranks.jsonl', 'w') as fo:
    for u, r in out.items(): fo.write(json.dumps(dict(uid=u, ranks=r)) + '\n')
print('ALL_DONE', len(out), flush=True)
