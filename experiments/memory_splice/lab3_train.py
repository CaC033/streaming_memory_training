"""Detail scorer trained on a question-free long-horizon target: full-KV teacher attention from all later chunks (mean per later chunk),
computed on LVBench videos themselves. Two folds by video (no questions used). For each fold: train on the other fold's videos (20% held out
for early stopping), evaluate teacher-mass capture on the fold's videos, save scorers to results/lab3_fold{f}/ for the QA evaluation."""
import os, glob, json, math, random, shutil, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEV = 'cuda'; torch.manual_seed(0); random.seed(0)
LV = {r['video']: r for f in sorted(glob.glob('results/lab3/lvbfut_p*.pt')) for r in torch.load(f, weights_only=False)}
vids = sorted(LV); folds = [vids[0::2], vids[1::2]]; print('videos', len(vids), [len(f) for f in folds], flush=True)
CK = torch.load('results/lab2_summary/label.pt', weights_only=False); NL = 9
class Enc(nn.Module):
    def __init__(s, base_layer=8, d=4096, h=256):
        super().__init__(); s.b = base_layer; s.ln = nn.LayerNorm(d); s.w1 = nn.Linear(d, h); s.lw = nn.Parameter(torch.zeros(NL)); s.le = nn.Parameter(torch.zeros(NL, h)); s.w2 = nn.Linear(h, d)
    def forward(s, Z, mu):
        Zc = Z - mu; base = Zc[:, s.b]; base = base / base.norm(dim=-1, keepdim=True)
        hh = F.gelu(s.w1(s.ln(Zc)) + s.le); hh = (hh * s.lw.softmax(0)[None, :, None]).sum(1)
        return F.normalize(base + s.w2(hh), dim=-1)
class Scorer(nn.Module):
    def __init__(s, cond):
        super().__init__(); s.cond = cond; s.c = nn.Linear(4096, 64) if cond else None
        s.mlp = nn.Sequential(nn.Linear(256 + 2 + (64 if cond else 0), 256), nn.GELU(), nn.Linear(256, 1))
    def forward(s, proj, use_rank, use_log, lab=None):
        x = [proj, use_rank[:, None], use_log[:, None]]
        if s.cond: x += [s.c(lab)]
        return s.mlp(torch.cat(x, -1)).squeeze(-1)
FC = Enc().to(DEV); FC.load_state_dict(CK['fc']); FC.eval(); MU = CK['mu'].to(DEV)
OLD = {nm: Scorer(c).to(DEV) for nm, c in [('label', True), ('nolabel', False)]}
for nm in OLD: OLD[nm].load_state_dict(torch.load(f'results/lab2_summary/scorer_{nm}.pt', weights_only=False)); OLD[nm].eval()
def batch(v):
    r = LV[v]; ks = [k for k in r['scorer'] if r['scorer'][k].get('evicted') and r['scorer'][k]['later_chunks'] >= 5]
    P = torch.cat([r['scorer'][k]['proj'].float() for k in ks]).to(DEV); UR = torch.cat([r['scorer'][k]['use_rank'] for k in ks]).to(DEV)
    UL = torch.log1p(torch.cat([r['scorer'][k]['use'] for k in ks]).clamp(min=0)).to(DEV); T = torch.cat([r['scorer'][k]['fut_mean'] for k in ks]).to(DEV).clamp(min=0)
    with torch.no_grad(): L = FC(torch.stack([r['feats'][k].float().mean(1) for k in ks]).to(DEV), MU)
    Lt = torch.cat([L[i:i + 1].expand(len(r['scorer'][k]['sel']), -1) for i, k in enumerate(ks)])
    return P, UR, UL, Lt, T / T.sum()
def mass(score, T, f=0.05): k = max(1, int(round(f * len(T)))); return float(T[score.topk(k).indices].sum())
rows = []
for fi, test in enumerate(folds):
    train = [v for v in vids if v not in test]; random.Random(fi).shuffle(train); va = train[:max(4, len(train) // 5)]; tr = train[len(va):]
    BT = [batch(v) for v in tr]; BV = [batch(v) for v in va]; BE = [batch(v) for v in test]
    od = f'results/lab3_fold{fi}'; os.makedirs(od, exist_ok=True); shutil.copy('results/lab2_summary/label.pt', f'{od}/label.pt')
    g = torch.Generator(device=DEV).manual_seed(0)
    res = {'later-use': np.mean([mass(b[2], b[4]) for b in BE]), 'random': np.mean([mass(torch.rand(len(b[4]), device=DEV, generator=g), b[4]) for b in BE])}
    with torch.no_grad():
        for nm in OLD: res[f'NExT-QA-trained scorer, {nm}'] = np.mean([mass(OLD[nm](*b[:3], b[3] if nm == 'label' else None), b[4]) for b in BE])
    for nm, cond in [('nolabel', False), ('label', True)]:
        torch.manual_seed(0); sc = Scorer(cond).to(DEV); opt = torch.optim.AdamW(sc.parameters(), lr=3e-4, weight_decay=0.01); best, bad, bst = -1, 0, None
        for step in range(6000):
            b = random.choice(BT); idx = torch.randperm(len(b[4]), device=DEV)[:8192]; t_ = b[4][idx]; t_ = t_ / t_.sum()
            s_ = sc(b[0][idx], b[1][idx], b[2][idx], b[3][idx] if cond else None); loss = -(t_ * s_.log_softmax(0)).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 250 == 0:
                with torch.no_grad(): vm = float(np.mean([mass(sc(*bb[:3], bb[3] if cond else None), bb[4]) for bb in BV]))
                print(f'  fold {fi} {nm} step {step} loss {float(loss):.3f} val mass@5% {vm:.3f}', flush=True)
                if vm > best + 1e-4: best, bad, bst = vm, 0, {k: x.clone() for k, x in sc.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 6: break
        sc.load_state_dict(bst); sc.eval(); torch.save(sc.state_dict(), f'{od}/scorer_{nm}.pt')
        with torch.no_grad(): res[f'future-use-trained scorer, {nm}'] = np.mean([mass(sc(*b[:3], b[3] if cond else None), b[4]) for b in BE])
    print('fold', fi, {k: round(float(v), 3) for k, v in res.items()}, flush=True)
    for k, v in res.items(): rows.append(dict(fold=fi, scorer=k, teacher_future_mass_at_5pct=round(float(v), 4)))
with open('results/lab3_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
json.dump({'folds': folds}, open('results/lab3_folds.json', 'w')); print('ALL_DONE', flush=True)
