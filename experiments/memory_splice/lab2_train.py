"""Stage 3. (a) layer scan (untrained per-layer mean as segment index); (b) segment label trained with question-evidence supervision:
label = normalize(centred layer-8 mean + zero-initialised residual from all 9 layers); question encoder likewise; losses = question->evidence-chunk
InfoNCE + co-evidence merge loss with a learned threshold (the runtime merge rule); (c) detail scorer predicting full-KV teacher attention
(listwise over a stream's sampled evicted tokens), with and without the chunk label as condition. Train/validation split by stream; early stopping."""
import os, json, glob, math, time, random, csv, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from collections import defaultdict
ap = argparse.ArgumentParser(); ap.add_argument('--steps', type=int, default=3000); ap.add_argument('--out', default='results/lab2_summary'); args = ap.parse_args()
DEV = 'cuda'; torch.manual_seed(0); random.seed(0); np.random.seed(0); R = 'results/lab2'; os.makedirs(args.out, exist_ok=True)
def load(p): return [r for f in sorted(glob.glob(f'{R}/{p}')) for r in torch.load(f, weights_only=False)]
TR = load('splice_train_p*.pt'); QB = torch.load(f'{R}/qbank.pt', weights_only=False); NL = 9; LNAMES = ['3', '7', '11', '15', '19', '23', '27', '31', '8 (output of 7)']
random.Random(0).shuffle(TR); VA = TR[:100]; TR = TR[100:]; print('train streams', len(TR), 'validation', len(VA), flush=True)
def cmean(r): return torch.stack([x.float().mean(1) for x in r['feats']])        # (nC, 9, 4096)
MU = torch.cat([cmean(r) for r in TR[:300]]).mean(0).to(DEV); MUQ = torch.stack([v.float() for v in QB.values()]).mean(0).to(DEV)
def major(c): v, f = max(c.items(), key=lambda x: x[1]); return v if f >= 0.5 else None
def q_items(r):
    out = [(r['question'], set(r['ev_chunks']))]
    for q in r.get('teacher_questions', []):
        v = r['question_videos'][q]; pos = {k for k, c in enumerate(r['cov']) if c.get(v, 0) >= 0.5}
        if pos and q != r['question']: out.append((q, pos))
    return out
class Enc(nn.Module):
    def __init__(s, base_layer=8, d=4096, h=256):
        super().__init__(); s.b = base_layer; s.ln = nn.LayerNorm(d); s.w1 = nn.Linear(d, h); s.lw = nn.Parameter(torch.zeros(NL)); s.le = nn.Parameter(torch.zeros(NL, h)); s.w2 = nn.Linear(h, d)
        nn.init.zeros_(s.w2.weight); nn.init.zeros_(s.w2.bias)
    def forward(s, Z, mu):        # Z (N, 9, 4096) centred by mu
        Zc = Z - mu; base = Zc[:, s.b]; base = base / base.norm(dim=-1, keepdim=True)
        hh = F.gelu(s.w1(s.ln(Zc)) + s.le); hh = (hh * s.lw.softmax(0)[None, :, None]).sum(1)
        return F.normalize(base + s.w2(hh), dim=-1)
def untrained(Z, mu, l): z = Z[:, l] - mu[l]; return F.normalize(z, dim=-1)
# ---------------- evaluation: retrieval on splice test and LVBench, segmentation on LVBench
TE = load('splice_test_p*.pt'); LV = load('lvb_p*.pt'); print('splice test', len(TE), 'LVBench videos', len(LV), flush=True)
def eval_retr(fc, fq):
    out = {}
    rs = []
    for r in TE:
        Zc = fc(cmean(r).to(DEV)); zq = fq(QB[r['question']].float().to(DEV)[None])[0]
        for d, a in r['asks'].items():
            cand = a['evicted']; ev = r['ev_chunks']
            if not cand or not all(e in cand for e in ev): continue
            o = [cand[i] for i in (Zc[cand] @ zq).argsort(descending=True).tolist()]; rs.append(len(set(o[:3]) & set(ev)) / len(ev))
    out['splice recall@3'] = float(np.mean(rs))
    rl = {3: [], 10: [], 30: []}
    for r in LV:
        Zc = fc(cmean(r).to(DEV)); cand = r['evicted']
        for x in r['questions']:
            ev = [k for k, (s0, s1) in enumerate(r['chunk_times']) if s0 < x['b'] + 1 and s1 > x['a'] and k in cand]
            if not ev: continue
            zq = fq(QB[x['question']].float().to(DEV)[None])[0]; o = [cand[i] for i in (Zc[cand] @ zq).argsort(descending=True).tolist()]
            for k in rl: rl[k].append(len(set(o[:k]) & set(ev)) / len(ev))
    for k in rl: out[f'LVBench recall@{k}'] = float(np.mean(rl[k]))
    return out
def online_segments(Z, tau):
    segs, lab = [], []
    for z in Z:
        if segs:
            S_ = torch.stack(segs); s = F.normalize(S_, dim=-1) @ z; j = int(s.argmax())
            if float(s[j]) >= tau: segs[j] = segs[j] + z; lab.append(j); continue
        segs.append(z.clone()); lab.append(len(segs) - 1)
    return lab
def eval_seg(fc, tau):
    cut, nseg, cover = [], [], []
    for r in LV:
        Zc = fc(cmean(r).to(DEV)); lab = online_segments(Zc, tau); nseg.append(len(set(lab)) / len(lab))
        for x in r['questions']:
            ev = [k for k, (s0, s1) in enumerate(r['chunk_times']) if s0 < x['b'] + 1 and s1 > x['a']]
            if len(ev) < 2: continue
            segs = [lab[k] for k in ev]; cut.append(len(set(segs)) > 1)
            big = max(set(segs), key=segs.count); cover.append(sum(l == big for l in lab) / len(ev))   # segment size relative to evidence span (1 = exact)
    return {'segments per chunk': float(np.mean(nseg)), 'evidence spans cut': float(np.mean(cut)), 'segment size / evidence span (median)': float(np.median(cover))}
rows = []
def add(name, d): rows.append(dict(model=name, **{k: round(v, 4) for k, v in d.items()})); print(name, {k: round(v, 3) for k, v in d.items()}, flush=True)
print('== (a) layer scan, untrained per-layer mean (question and chunk at the same layer)', flush=True)
for l in range(NL):
    with torch.no_grad(): add(f'untrained mean, layer {LNAMES[l]}', eval_retr(lambda Z, l=l: untrained(Z, MU, l), lambda Z, l=l: untrained(Z, MUQ, l)))
with torch.no_grad():
    for t in [0.4, 0.6, 0.7, 0.8]: add(f'untrained layer 8, merge threshold {t}', eval_seg(lambda Z: untrained(Z, MU, 8), t))
# ---------------- (b) segment label training
def batch_streams(rs):
    Zs, pos_q, qs, pairs = [], [], [], []
    off = 0
    for r in rs:
        Z = cmean(r); n = len(Z); Zs.append(Z); maj = [major(c) for c in r['cov']]
        for q, pos in q_items(r):
            qs.append(QB[q].float()); m = torch.zeros(n, dtype=torch.bool); m[list(pos)] = True; pos_q.append((off, n, m))
        i, j = torch.triu_indices(n, n, 1); same = torch.tensor([maj[a] is not None and maj[a] == maj[b] for a, b in zip(i.tolist(), j.tolist())])
        pairs.append((i + off, j + off, same)); off += n
    return torch.cat(Zs).to(DEV), torch.stack(qs).to(DEV), pos_q, pairs
fc, fq = Enc().to(DEV), Enc().to(DEV); tau_m = nn.Parameter(torch.tensor(0.4, device=DEV)); kappa = nn.Parameter(torch.tensor(20.0, device=DEV)); temp = nn.Parameter(torch.tensor(math.log(20.0), device=DEV))
ps = list(fc.parameters()) + list(fq.parameters()) + [tau_m, kappa, temp]; opt = torch.optim.AdamW(ps, lr=1e-4, weight_decay=0.05)
def label_loss(rs, train=True):
    Z, Qz, pos_q, pairs = batch_streams(rs)
    with torch.set_grad_enabled(train):
        zc = fc(Z, MU); zq = fq(Qz, MUQ); lr_ = 0
        for qi, (o, n, m) in enumerate(pos_q):
            s = temp.exp() * zc[o:o + n] @ zq[qi]; lr_ = lr_ + torch.logsumexp(s, 0) - torch.logsumexp(s[m.to(DEV)], 0)
        lr_ = lr_ / len(pos_q); lm_, wsum = 0, 0
        for i, j, same in pairs:
            if len(i) == 0: continue
            cs = (zc[i] * zc[j]).sum(-1); y = same.float().to(DEV); w = torch.where(y > 0, 0.5 / y.mean().clamp(min=1e-3), 0.5 / (1 - y).mean().clamp(min=1e-3))
            lm_ = lm_ + (F.binary_cross_entropy_with_logits(kappa * (cs - tau_m), y, reduction='none') * w).mean(); wsum += 1
        return lr_ + lm_ / max(1, wsum), float(lr_), float(lm_ / max(1, wsum))
best, best_state, bad = 1e9, None, 0; t0 = time.time()
for step in range(args.steps):
    rs = random.sample(TR, 8); loss, a, b = label_loss(rs); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step()
    if step % 100 == 0 or step == args.steps - 1:
        with torch.no_grad(): vl = np.mean([label_loss(VA[i:i + 10], False)[0].item() for i in range(0, len(VA), 10)])
        print(f'  label step {step} train {a:.3f}/{b:.3f} val {vl:.4f} tau {float(tau_m):.3f} {time.time() - t0:.0f}s', flush=True)
        if vl < best - 1e-4: best, bad = vl, 0; best_state = ({k: v.clone() for k, v in fc.state_dict().items()}, {k: v.clone() for k, v in fq.state_dict().items()}, float(tau_m))
        else:
            bad += 1
            if bad >= 6: print('  early stop', flush=True); break
fc.load_state_dict(best_state[0]); fq.load_state_dict(best_state[1]); TAU_L = best_state[2]; fc.eval(); fq.eval()
torch.save(dict(fc=fc.state_dict(), fq=fq.state_dict(), tau=TAU_L, mu=MU.cpu(), muq=MUQ.cpu()), f'{args.out}/label.pt')
with torch.no_grad():
    add('trained label (question-evidence supervision)', eval_retr(lambda Z: fc(Z, MU), lambda Z: fq(Z, MUQ)))
    add(f'trained label, learned merge threshold {TAU_L:.3f}', eval_seg(lambda Z: fc(Z, MU), TAU_L))
    for t in [0.6, 0.7, 0.8]: add(f'trained label, merge threshold {t}', eval_seg(lambda Z: fc(Z, MU), t))
# ---------------- (c) detail scorer
class Scorer(nn.Module):
    def __init__(s, cond):
        super().__init__(); s.cond = cond; s.c = nn.Linear(4096, 64) if cond else None
        s.mlp = nn.Sequential(nn.Linear(256 + 2 + (64 if cond else 0), 256), nn.GELU(), nn.Linear(256, 1))
    def forward(s, proj, use_rank, use_log, lab=None):
        x = [proj, use_rank[:, None], use_log[:, None]]
        if s.cond: x += [s.c(lab)]
        return s.mlp(torch.cat(x, -1)).squeeze(-1)
def scorer_batch(r):
    ks = [k for k in r['evicted'] if k in r['scorer'] and 'teacher' in r['scorer'][k] and 'use' in r['scorer'][k]]
    if not ks: return None
    P = torch.cat([r['scorer'][k]['proj'].float() for k in ks]).to(DEV); UR = torch.cat([r['scorer'][k]['use_rank'] for k in ks]).to(DEV)
    UL = torch.log1p(torch.cat([r['scorer'][k]['use'] for k in ks]).clamp(min=0)).to(DEV); T = torch.cat([r['scorer'][k]['teacher'] for k in ks]).to(DEV)
    with torch.no_grad(): L = fc(cmean(r)[ks].to(DEV), MU)
    Lt = torch.cat([L[i:i + 1].expand(len(r['scorer'][k]['sel']), -1) for i, k in enumerate(ks)])
    return P, UR, UL, Lt, T / T.sum().clamp(min=1e-12)
def mass_at(score, T, frac=0.05): k = max(1, int(round(frac * len(T)))); return float(T[score.topk(k).indices].sum())
SB_TR = [b for b in (scorer_batch(r) for r in TR) if b is not None]; SB_VA = [b for b in (scorer_batch(r) for r in VA) if b is not None]; del TR
print('scorer streams', len(SB_TR), len(SB_VA), flush=True)
g = torch.Generator(device=DEV).manual_seed(0)
add('scorer reference: later-use', dict(**{f'teacher mass @{int(f*100)}%': float(np.mean([mass_at(b[2], b[4], f) for b in SB_VA])) for f in [0.05, 0.1]}))
add('scorer reference: random', dict(**{f'teacher mass @{int(f*100)}%': float(np.mean([mass_at(torch.rand(len(b[4]), device=DEV, generator=g), b[4], f) for b in SB_VA])) for f in [0.05, 0.1]}))
for cond in [False, True]:
    torch.manual_seed(0); sc = Scorer(cond).to(DEV); opt = torch.optim.AdamW(sc.parameters(), lr=3e-4, weight_decay=0.01); best, bad, bst = -1, 0, None
    for step in range(4000):
        b = random.choice(SB_TR); s_ = sc(b[0], b[1], b[2], b[3]); loss = -(b[4] * s_.log_softmax(0)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 200 == 0:
            with torch.no_grad(): v = float(np.mean([mass_at(sc(*bb[:4]), bb[4]) for bb in SB_VA]))
            if v > best + 1e-4: best, bad, bst = v, 0, {k: x.clone() for k, x in sc.state_dict().items()}
            else:
                bad += 1
                if bad >= 5: break
    sc.load_state_dict(bst); sc.eval(); torch.save(sc.state_dict(), f'{args.out}/scorer_{"label" if cond else "nolabel"}.pt')
    with torch.no_grad(): add(f'trained scorer, {"with" if cond else "without"} segment label', {f'teacher mass @{int(f*100)}%': float(np.mean([mass_at(sc(*bb[:4]), bb[4], f) for bb in SB_VA])) for f in [0.05, 0.1]})
keys = sorted({k for r in rows for k in r}, key=lambda k: (k != 'model', k))
with open(f'{args.out}/summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=keys); w.writeheader(); w.writerows(rows)
print('ALL_DONE', flush=True)
