"""Evo-3 stage 1 (oracle gate): can added delta-rule counter heads with step size in [0,2] keep a running count of repeated action instances
where the same heads with step size in [0,1] cannot? Breakfast local subset (bf_feat.pt: frame-pair means at inputs of GDN layers 8/12/16/20, chunks encoded alone).
Sequence = N in 1..10 instances of one action class (concatenated frame pairs); the gate is the ground-truth instance mask (identity elsewhere),
so only instance frame pairs are fed. 8 heads (2 per layer), d=64, alpha=1, S <- (I - beta k k^T) S + beta k v^T, k unit-norm; beta = bmax*sigmoid(b_head).
Readout at each instance end: linear probe on the 8 states -> count class. Split by participant. Pre-registered kill: treatment exact accuracy (counts <= 10)
< 0.6, or treatment - control < 0.2."""
import torch, numpy as np, json, random, collections, torch.nn.functional as F
torch.manual_seed(0); random.seed(0); np.random.seed(0); DEV = 'cuda'
data = torch.load('results/bf_feat.pt', weights_only=False)
parts = sorted({d['participant'] for d in data}); test_p = set(parts[::4]); print('participants', len(parts), 'test', sorted(test_p))
pools = {'train': collections.defaultdict(list), 'test': collections.defaultdict(list)}
for d in data:
    sp = 'test' if d['participant'] in test_p else 'train'; sec = d['fp_sec']
    for l in d['labels']:
        if l['label'] == 'SIL': continue
        a, b = l['start'] / d['fps'], l['end'] / d['fps']; idx = np.where((sec >= a) & (sec < b))[0]
        if len(idx) >= 2: pools[sp][l['label']].append(d['H'][idx].float())
acts = [a for a in pools['train'] if len(pools['train'][a]) >= 3 and len(pools['test'].get(a, [])) >= 1]
print('actions', len(acts), {a: (len(pools['train'][a]), len(pools['test'][a])) for a in acts})
mu = torch.cat([x for a in acts for x in pools['train'][a]]).mean(0); sd = torch.cat([x for a in acts for x in pools['train'][a]]).std(0) + 1e-3
def sample(sp, B):
    seqs, ends = [], []
    for _ in range(B):
        a = random.choice(acts); N = random.randint(1, 10); xs, e, t = [], [], 0
        for _ in range(N):
            x = random.choice(pools[sp][a]); keep = max(2, int(len(x) * random.uniform(0.7, 1.0))); s0 = random.randint(0, len(x) - keep); x = x[s0:s0 + keep]
            xs.append(x); t += len(x); e.append(t - 1)
        seqs.append(torch.cat(xs)); ends.append(e)
    L = max(len(s) for s in seqs); X = torch.zeros(B, L, 4, 4096); M = torch.zeros(B, L)
    for i, s in enumerate(seqs): X[i, :len(s)] = (s - mu) / sd; M[i, :len(s)] = 1
    return X.to(DEV), M.to(DEV), ends
class Counter(torch.nn.Module):
    def __init__(s, bmax, d=64, H=8):
        super().__init__(); s.bmax = bmax; s.H = H; s.d = d
        s.Wk = torch.nn.Parameter(torch.randn(4, 2, 4096, d) / 64); s.Wv = torch.nn.Parameter(torch.randn(4, 2, 4096, d) / 64)
        s.b = torch.nn.Parameter(torch.zeros(H)); q, _ = torch.linalg.qr(torch.randn(H, d, d)); s.S0 = torch.nn.Parameter(q * 0.5)
        s.ro = torch.nn.Linear(H * d * d, 11); s.ln = torch.nn.LayerNorm(H * d * d)
    def forward(s, X, M, ends):
        B, L = X.shape[:2]; k = F.normalize(torch.einsum('btld,lhde->btlhe', X, s.Wk).reshape(B, L, s.H, s.d), dim=-1)
        v = torch.einsum('btld,lhde->btlhe', X, s.Wv).reshape(B, L, s.H, s.d); beta = s.bmax * torch.sigmoid(s.b)
        S = s.S0[None].expand(B, -1, -1, -1).clone(); outs = {}
        endset = collections.defaultdict(list)
        for i, e in enumerate(ends):
            for j, t in enumerate(e): endset[t].append((i, j))
        for t in range(L):
            bt = (beta[None] * M[:, t, None])[..., None, None]; kt = k[:, t][..., :, None]
            S = S - bt * kt @ (kt.transpose(-1, -2) @ S) + bt * kt @ v[:, t][..., None, :]
            if t in endset: outs[t] = S
        logits, ys = [], []
        for t, lst in endset.items():
            ii = torch.tensor([i for i, _ in lst], device=DEV); logits.append(s.ro(s.ln(outs[t][ii].flatten(1)))); ys += [j + 1 for _, j in lst]
        return torch.cat(logits), torch.tensor(ys, device=DEV)
res = {}
for name, bmax in [('step size in [0,2]', 2.0), ('step size in [0,1]', 1.0)]:
    torch.manual_seed(0); random.seed(0); m = Counter(bmax).to(DEV); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    for it in range(2500):
        X, M, E = sample('train', 32); lg, y = m(X, M, E); loss = F.cross_entropy(lg, y); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 500 == 0: print(name, it, round(float(loss), 3), 'beta', [round(float(x), 2) for x in (bmax * torch.sigmoid(m.b)).tolist()], flush=True)
    m.eval(); corr = collections.Counter(); tot = collections.Counter(); ctr = collections.Counter(); ttr = collections.Counter()
    with torch.no_grad():
        for sp, C, T_ in [('test', corr, tot), ('train', ctr, ttr)]:
            random.seed(1)
            for _ in range(40):
                X, M, E = sample(sp, 32); lg, y = m(X, M, E); p = lg.argmax(-1)
                for yy, pp in zip(y.tolist(), p.tolist()): T_[yy] += 1; C[yy] += int(yy == pp)
    res[name] = dict(test_exact=sum(corr.values()) / sum(tot.values()), train_exact=sum(ctr.values()) / sum(ttr.values()),
                     test_by_count={c: round(corr[c] / tot[c], 3) for c in sorted(tot)}, beta=[round(float(x), 2) for x in (bmax * torch.sigmoid(m.b)).tolist()])
    print(name, json.dumps(res[name]), flush=True)
d = res['step size in [0,2]']['test_exact'] - res['step size in [0,1]']['test_exact']
print('treatment - control (test exact):', round(d, 3), '| pre-registered pass:', res['step size in [0,2]']['test_exact'] >= 0.6 and d >= 0.2)
json.dump(res, open('results/bf_count.json', 'w'), indent=1); print('ALL_DONE')
