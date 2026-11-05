"""Segment-label module: attention pooling over a chunk's layer-8 (or ViT-output) visual token states -> 256-d label.
Losses: temporal contrast (Breakfast training persons: next chunk of the same video = positive), relational distillation from the summary-token state,
question alignment (splice training streams: each chunk is positive for the NExT-QA questions of the video it mostly covers).
Evaluation: Breakfast segmentation on held-out persons; evidence-chunk recall on splice test (same positions as landmark.py) and on LVBench."""
import os, json, glob, random, itertools, math, time, argparse, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from collections import Counter, defaultdict
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--variants', default='all'); ap.add_argument('--out', default='results/lab_summary')
args = ap.parse_args(); DEV = 'cuda'; torch.manual_seed(0); random.seed(0); np.random.seed(0)
R = 'results/lab'
def load(pat): return [r for f in sorted(glob.glob(f'{R}/{pat}')) for r in torch.load(f, weights_only=False)]
BF = torch.load(f'{R}/bf.pt', weights_only=False); QB = torch.load(f'{R}/qbank.pt', weights_only=False)
TR = load('splice_train_p*.pt'); print('breakfast chunks', len(BF['vid']), 'train streams', len(TR), 'questions', len(QB), flush=True)
# ---------------- question bank for training streams (NExT-QA questions of each training video)
QV = defaultdict(list)
for x in json.load(open('data/splice_train.json')):
    v = [sg['video'] for sg in x['segments'] if sg['role'] == 'evidence'][0]
    if x['question'] not in QV[v]: QV[v].append(x['question'])
test_videos = {[sg['video'] for sg in x['segments'] if sg['role'] == 'evidence'][0] for x in json.load(open('data/splice_test.json'))}
print('train videos with questions', len(QV), 'overlap with test evidence videos', len(set(QV) & test_videos), flush=True)
# ---------------- model
class Pool(nn.Module):
    def __init__(s, d_in=4096, d=512, m=4, out=256):
        super().__init__(); s.norm = nn.LayerNorm(d_in); s.proj = nn.Linear(d_in, d); s.q = nn.Parameter(torch.randn(m, d) * 0.02); s.out = nn.Linear(m * d, out); s.d = d
    def forward(s, X, M):
        h = s.proj(s.norm(X)); a = (h @ s.q.T) / math.sqrt(s.d); a = a.masked_fill(~M[..., None], -1e4); w = a.softmax(1)
        return F.normalize(s.out((w.transpose(1, 2) @ h).flatten(1)), dim=-1)
def pad(xs):
    T = max(x.shape[0] for x in xs); X = torch.zeros(len(xs), T, xs[0].shape[1], dtype=torch.float16); M = torch.zeros(len(xs), T, dtype=torch.bool)
    for i, x in enumerate(xs): X[i, :len(x)] = x; M[i, :len(x)] = True
    return X.to(DEV, non_blocking=True), M.to(DEV)
def enc(model, xs, grad=False, bs=256):
    out = []
    for i in range(0, len(xs), bs):
        X, M = pad(xs[i:i + bs])
        with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.bfloat16): out.append(model(X, M).float())
    return torch.cat(out)
def nce_multi(sim, pos):   # sim (Q, N), pos bool (Q, N)
    lse_all = torch.logsumexp(sim, 1); lse_pos = torch.logsumexp(sim.masked_fill(~pos, -1e4), 1); return (lse_all - lse_pos).mean()
# ---------------- Breakfast data
vid = np.array(BF['vid']); seg = np.array(BF['seg']); cov = BF['cov']; part = np.array([v.split('_')[0] for v in vid]); dish = np.array([v.split('_', 1)[1] for v in vid])
act = np.array([max(c, key=c.get) if c else 'none' for c in cov]); pur = np.array([max(c.values()) / sum(c.values()) if c else 0 for c in cov])
TRP = {'P03', 'P04', 'P05', 'P06', 'P07', 'P08'}; tr = np.isin(part, list(TRP)); te = ~tr; BG = {'SIL', 'none'}
byv = defaultdict(list)
for i in range(len(vid)): byv[vid[i]].append(i)
for v in byv: byv[v].sort(key=lambda i: seg[i])
nxt = [(a, b) for v, l in byv.items() if v.split('_')[0] in TRP for a, b in zip(l[:-1], l[1:]) if seg[b] == seg[a] + 1]
SUM = torch.stack(BF['SUM']).float(); SUM = F.normalize(SUM - SUM[torch.tensor(tr)].mean(0), dim=-1)
# ---------------- splice training pairs
def stream_items(r):
    """questions with positive chunks for one training stream"""
    items = []
    vids = {v for c in r['cov'] for v, f in c.items() if f >= 0.5}
    for v in vids:
        if v not in QV: continue
        pos = [k for k, c in enumerate(r['cov']) if c.get(v, 0) >= 0.5]
        for q in QV[v]: items.append((q, v, pos))
    return items
ITEMS = [stream_items(r) for r in TR]; print('training question-chunk items', sum(len(x) for x in ITEMS), flush=True)
def major(c): v, f = max(c.items(), key=lambda x: x[1]); return v if f >= 0.5 else None
# ---------------- evaluation helpers
def comb2(n): return n * (n - 1) / 2
def ari(a, b):
    ct = Counter(zip(a, b)); A = Counter(a); B = Counter(b); n = len(a)
    s = sum(comb2(v) for v in ct.values()); sa = sum(comb2(v) for v in A.values()); sb = sum(comb2(v) for v in B.values())
    e = sa * sb / comb2(n); mx = (sa + sb) / 2
    return (s - e) / (mx - e) if mx != e else 1.0
def auc(pos, neg):
    if len(pos) == 0 or len(neg) == 0: return float('nan')
    x = np.concatenate([pos, neg]); r = x.argsort(kind='stable').argsort() + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
def run_cos(X, idx, th):
    keys, lab = [], []
    for b in idx:
        x = X[b]
        if keys:
            K = np.stack(keys); s = (K / np.linalg.norm(K, axis=1, keepdims=True)) @ x; j = int(s.argmax())
            if s[j] >= th: keys[j] = keys[j] + x; lab.append(j); continue
        keys.append(x.copy()); lab.append(len(keys) - 1)
    return lab
def streams(persons, n, seed):
    rr = random.Random(seed); byp = defaultdict(list)
    for v, l in byv.items():
        if v.split('_')[0] in persons and len(l) >= 2: byp[v.split('_')[0]].append(v)
    ps = [p for p, l in byp.items() if len(l) >= 4]; out = []
    for _ in range(n):
        pick = rr.sample(byp[rr.choice(ps)], 4); visits = []
        for v in pick:
            l = byv[v]; h = (len(l) + 1) // 2; visits += [(v, 0, l[:h]), (v, 1, l[h:])]
        while True:
            rr.shuffle(visits); pos = {(v, k): j for j, (v, k, _) in enumerate(visits)}
            if all(pos[(v, 0)] + 1 < pos[(v, 1)] for v in pick): break
        idx = [i for _, _, l in visits for i in l]; out.append((idx, [vid[i] for i in idx]))
    return out
S_tr = streams(TRP, 60, 1); S_te = streams(set(part) - TRP, 150, 2)
vids_tr = [v for v in byv if v.split('_')[0] in TRP and len(byv[v]) >= 3]; vids_te = [v for v in byv if v.split('_')[0] not in TRP and len(byv[v]) >= 3]
fg = (pur >= 0.7) & ~np.isin(act, list(BG)); ti = np.where(te)[0]
def eval_bf(X, center=True):
    X = X.astype(np.float32)
    if center: X = X - X[tr].mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True); S = X @ X.T; r = {}
    I = ti[:, None]; J = ti[None, :]; up = np.triu(np.ones((len(ti), len(ti)), bool), 1); Ss = S[np.ix_(ti, ti)]
    sp = part[I] == part[J]; sv = vid[I] == vid[J]; far = np.abs(seg[I] - seg[J]) > 1; ff = fg[I] & fg[J]; sa = act[I] == act[J]
    m = up & sv & far & ff; r['action AUC, same video'] = auc(Ss[m & sa], Ss[m & ~sa])
    m = up & ~sp & ff; r['action AUC, across kitchens'] = auc(Ss[m & sa], Ss[m & ~sa])
    r['dish AUC, same kitchen'] = auc(Ss[up & sp & sv], Ss[up & sp & ~sv])
    bp, bn = [], []
    for v in vids_te:
        l = byv[v]
        for a, b in zip(l[:-1], l[1:]):
            if act[a] in BG or act[b] in BG: continue
            (bp if act[a] != act[b] else bn).append(1 - S[a, b])
    r['action change AUC'] = auc(np.array(bp), np.array(bn))
    ev_v = lambda vs, th: float(np.mean([ari([act[i] for i in byv[v]], run_cos(X, byv[v], th)) for v in vs]))
    ev_s = lambda ss, th: float(np.mean([ari(t, run_cos(X, i, th)) for i, t in ss]))
    grid = np.arange(-0.2, 0.99, 0.05)
    th = max(grid, key=lambda t: ev_v(vids_tr, t)); r['online action ARI'] = ev_v(vids_te, th); r['segments per video'] = float(np.mean([len(set(run_cos(X, byv[v], th))) for v in vids_te]))
    th2 = max(grid, key=lambda t: ev_s(S_tr, t)); r['online interleaved dish ARI'] = ev_s(S_te, th2)
    return r
def retr(qlab, clab, cand, ev, ks=(3, 10)):
    s = (clab[cand] @ qlab).cpu().numpy(); order = [cand[i] for i in np.argsort(-s)]; out = {}
    for k in ks: out[f'recall@{k}'] = len(set(order[:k]) & set(ev)) / len(ev); out[f'random recall@{k}'] = min(k, len(cand)) / len(cand)
    rk = min(order.index(e) for e in ev if e in order); out['best evidence rank percentile'] = rk / len(cand); return out
# ---------------- training
def train(kind, inp, steps):
    torch.manual_seed(0); random.seed(0)
    ce = Pool().to(DEV); qe = Pool().to(DEV) if 'question' in kind or kind == 'joint' else None
    ps = list(ce.parameters()) + (list(qe.parameters()) if qe else []); tau = nn.Parameter(torch.tensor(math.log(1 / 0.07), device=DEV)); ps.append(tau)
    opt = torch.optim.AdamW(ps, lr=3e-4, weight_decay=0.01); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=0.05)
    use_t = kind in ('temporal', 'temporal+distill', 'joint'); use_d = kind in ('temporal+distill', 'joint'); use_q = kind in ('question', 'joint')
    BFX = BF['F8'] if inp == 'L8' else BF['F0']; key = 'F8' if inp == 'L8' else 'F0'; t0 = time.time(); log = []
    for step in range(steps):
        loss = 0.; parts = {}
        if use_t:
            pr = random.sample(nxt, 128); a = [p[0] for p in pr]; b = [p[1] for p in pr]
            z = enc(ce, [BFX[i] for i in a + b], grad=True); za, zb = z[:128], z[128:]
            sim = tau.exp().clamp(max=100) * za @ zb.T
            same = torch.tensor([[vid[i] == vid[j] and abs(int(seg[i]) - int(seg[j])) <= 1 for j in b] for i in a], device=DEV)
            pos = torch.eye(128, dtype=torch.bool, device=DEV); sim = sim.masked_fill(same & ~pos, -1e4)
            lt = 0.5 * (nce_multi(sim, pos) + nce_multi(sim.T, pos)); loss = loss + lt; parts['temporal'] = float(lt)
            if use_d:
                zz = torch.cat([za, zb]); idx = torch.tensor(a + b); T_ = (SUM[idx] @ SUM[idx].T).to(DEV); S_ = zz @ zz.T
                off = ~torch.eye(len(idx), dtype=torch.bool, device=DEV); ld = ((S_ - T_)[off] ** 2).mean() * 10; loss = loss + ld; parts['distill'] = float(ld)
        if use_q:
            bs = random.sample(range(len(TR)), 8); chunks, owner = [], []
            for si in bs:
                for k, x in enumerate(TR[si][key]): chunks.append(x); owner.append((si, k))
            zc = enc(ce, chunks, grad=True); majv = [major(TR[si]['cov'][k]) for si, k in owner]
            qs, posm = [], []
            for si in bs:
                its = ITEMS[si]
                for q, v, _ in random.sample(its, min(8, len(its))):
                    qs.append(QB[q]); posm.append([mv == v for mv in majv])
            if qs:
                zq = enc(qe, qs, grad=True); sim = tau.exp().clamp(max=100) * zq @ zc.T
                lq = nce_multi(sim, torch.tensor(posm, device=DEV)); loss = loss + lq; parts['question'] = float(lq)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); sched.step()
        if step % 200 == 0 or step == steps - 1:
            print(f'  [{kind} {inp}] step {step} ' + ' '.join(f'{k} {v:.3f}' for k, v in parts.items()) + f' tau {float(tau.exp()):.1f} {time.time() - t0:.0f}s', flush=True)
    ce.eval(); qe.eval() if qe else None; return ce, qe
# ---------------- run
os.makedirs(args.out, exist_ok=True); rows = []
def add(name, inp, d): rows.append(dict(model=name, input=inp, **{k: round(v, 4) if isinstance(v, float) else v for k, v in d.items()})); print(name, inp, {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}, flush=True)
print('== Breakfast, untrained references', flush=True)
add('visual mean (untrained)', 'L8', eval_bf(torch.stack([x.float().mean(0) for x in BF['F8']]).numpy()))
add('visual mean (untrained)', 'L0', eval_bf(torch.stack([x.float().mean(0) for x in BF['F0']]).numpy()))
add('summary token (untrained)', 'L8', eval_bf(SUM.numpy(), center=False))
VAR = [('temporal', 'L8'), ('temporal+distill', 'L8'), ('question', 'L8'), ('joint', 'L8'), ('temporal', 'L0'), ('question', 'L0'), ('joint', 'L0')]
if args.variants != 'all': VAR = [v for v in VAR if f'{v[0]}/{v[1]}' in args.variants.split(',')]
MODELS = {}
for kind, inp in VAR:
    ce, qe = train(kind, inp, args.steps); MODELS[(kind, inp)] = (ce, qe)
    with torch.no_grad(): Z = enc(ce, BF['F8'] if inp == 'L8' else BF['F0']).cpu().numpy()
    add(kind, inp, eval_bf(Z, center=False)); torch.save({'ce': ce.state_dict(), 'qe': qe.state_dict() if qe else None}, f'{args.out}/{kind}_{inp}.pt')
del TR; torch.cuda.empty_cache()
# ---------------- splice test retrieval
TE = load('splice_test_p*.pt'); print('splice test samples', len(TE), flush=True)
RT = defaultdict(list)
mu8 = torch.stack([x.float().mean(0) for r in TE for x in r['F8']]).mean(0); muq = torch.stack([QB[r['question']].float().mean(0) for r in TE]).mean(0)
for r in TE:
    for d, a in r['asks'].items():
        cand = a['evicted']; ev = r['ev_chunks']
        if not cand or not all(e in cand for e in ev): continue
        base_c = F.normalize(torch.stack([x.float().mean(0) for x in r['F8']]) - mu8, dim=-1).to(DEV); base_q = F.normalize(QB[r['question']].float().mean(0) - muq, dim=0).to(DEV)
        RT[('visual mean vs question mean (untrained)', 'L8')].append(retr(base_q, base_c, cand, ev))
        for (kind, inp), (ce, qe) in MODELS.items():
            if qe is None: continue
            with torch.no_grad(): zc = enc(ce, r['F8'] if inp == 'L8' else r['F0']); zq = enc(qe, [QB[r['question']]])[0]
            RT[(kind, inp)].append(retr(zq, zc, cand, ev))
print('== splice test evidence finding (earlier reference on the same positions: landmark 0.256, exact attention scoring 0.337, top-3)', flush=True)
for (name, inp), L in RT.items(): add('splice: ' + name, inp, dict(n=len(L), **{k: float(np.mean([x[k] for x in L])) for k in L[0]}))
json.dump({f'{k[0]}|{k[1]}': v for k, v in RT.items()}, open(f'{args.out}/splice_retrieval.json', 'w'))
del TE
# ---------------- LVBench retrieval (layer-8 models only)
LV = load('lvb_p*.pt'); print('LVBench videos', len(LV), flush=True); RL = defaultdict(list)
for r in LV:
    ct = r['chunk_times']; cand = r['evicted']
    base_c = F.normalize(torch.stack([x.float().mean(0) for x in r['F8']]) - mu8, dim=-1).to(DEV)
    Zs = {}
    with torch.no_grad():
        for (kind, inp), (ce, qe) in MODELS.items():
            if qe is not None and inp == 'L8': Zs[kind] = enc(ce, r['F8'])
    for x in r['questions']:
        ev = [k for k, (s0, s1) in enumerate(ct) if s0 < x['b'] + 1 and s1 > x['a']]; ev = [e for e in ev if e in cand]
        if not ev: continue
        base_q = F.normalize(QB[x['question']].float().mean(0) - muq, dim=0).to(DEV)
        RL[('visual mean vs question mean (untrained)', 'L8')].append(dict(retr(base_q, base_c, cand, ev, ks=(3, 10, 30)), video=r['video']))
        for kind, zc in Zs.items():
            with torch.no_grad(): zq = enc(MODELS[(kind, 'L8')][1], [QB[x['question']]])[0]
            RL[(kind, 'L8')].append(dict(retr(zq, zc, cand, ev, ks=(3, 10, 30)), video=r['video']))
print('== LVBench evidence finding (transfer, question at video end)', flush=True)
for (name, inp), L in RL.items(): add('LVBench: ' + name, inp, dict(n=len(L), **{k: float(np.mean([x[k] for x in L])) for k in L[0] if k != 'video'}))
json.dump({f'{k[0]}|{k[1]}': v for k, v in RL.items()}, open(f'{args.out}/lvb_retrieval.json', 'w'))
keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('model', 'input'), k))
with open(f'{args.out}/summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=keys); w.writeheader(); w.writerows(rows)
print('ALL_DONE', flush=True)
