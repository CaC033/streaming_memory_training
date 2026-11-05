"""Stage 5 training. Coarse-token builder per full-attention layer and kv head: M learned probes pool a group's evicted keys/values by
softmax(probe . key / tau) (exactly computable online); coarse key = pooled key * (1 + softplus(a_m) * log n_group) + offset_m; coarse value =
pooled value. Loss per query head: relative error of the attention output over coarse tokens vs over all evicted tokens, plus lambda * squared
log-mass error. Groups: fixed 8-chunk groups and untrained-index segments (alternating). Two folds by video (results/lab3_folds.json)."""
import os, glob, json, math, random, time, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEV = 'cuda'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]; M = 16; LAM = 0.1
folds = json.load(open('results/lab3_folds.json'))['folds']
class Builder(nn.Module):
    def __init__(s, M=M, d=256, nh=4, nl=8):
        super().__init__(); g = torch.Generator().manual_seed(0)
        s.P = nn.Parameter(torch.randn(nl, nh, M, d, generator=g)); s.a = nn.Parameter(torch.full((nl, nh, M), -4.0)); s.off = nn.Parameter(torch.zeros(nl, nh, M, d))
        s.logtau = nn.Parameter(torch.zeros(nl))
    def coarse(s, i, K, V, grp, counts):
        """K, V (nh, n, d) members; grp (n,) group ids; counts (G,) full member counts -> keys/values (nh, G*M, d)"""
        nh, n, d = K.shape; G = int(counts.numel())
        z = torch.einsum('hnd,hmd->hnm', K.float(), s.P[i]) / math.sqrt(d) / s.logtau[i].exp()          # (nh, n, M)
        idx = grp.view(1, n, 1).expand(nh, n, M)
        mx = torch.full((nh, G, M), -1e30, device=K.device).scatter_reduce(1, idx, z, 'amax', include_self=True)
        w = (z - mx.gather(1, idx)).exp()
        sw = torch.zeros(nh, G, M, device=K.device).scatter_add(1, idx, w)
        wk = torch.zeros(nh, G, M, d, device=K.device).index_add_(1, grp, w.unsqueeze(-1) * K.float().unsqueeze(2))
        wv = torch.zeros(nh, G, M, d, device=K.device).index_add_(1, grp, w.unsqueeze(-1) * V.float().unsqueeze(2))
        kb = wk / sw.unsqueeze(-1).clamp(min=1e-20); vb = wv / sw.unsqueeze(-1).clamp(min=1e-20)
        sc = 1 + F.softplus(s.a[i]).unsqueeze(1) * counts.float().clamp(min=1).log().view(1, G, 1)
        kc = kb * sc.unsqueeze(-1) + s.off[i].unsqueeze(1); keep = (counts > 0).view(1, G, 1, 1).expand_as(kc)
        return kc.reshape(nh, G * M, d), vb.reshape(nh, G * M, d), (counts > 0).repeat_interleave(M)
def loss_layer(bld, i, L, rec, kind, qsel=None):
    K, V = L['K'].to(DEV), L['V'].to(DEV); grp = rec['grp_' + kind].to(DEV); cnt = rec['count_' + kind].to(DEV)
    kc, vc, valid = bld.coarse(i, K, V, grp, cnt)
    Q = L['Q'].to(DEV); O = L['O'].to(DEV).float(); Lt = L['L'].to(DEV)
    if qsel is not None: Q, O, Lt = Q[:, qsel], O[:, qsel], Lt[:, qsel]
    rep = Q.shape[0] // kc.shape[0]; kcr = kc.repeat_interleave(rep, 0); vcr = vc.repeat_interleave(rep, 0)
    lg = torch.einsum('hqd,hcd->hqc', Q.float(), kcr) / 16.0; lg = lg.masked_fill(~valid.view(1, 1, -1), -1e30)
    Lc = torch.logsumexp(lg, -1); Oc = torch.einsum('hqc,hcd->hqd', lg.softmax(-1), vcr)
    rel = ((Oc - O) ** 2).sum(-1) / (O ** 2).sum(-1).clamp(min=1e-6)
    return rel.mean() + LAM * ((Lc - Lt) ** 2).mean(), float(rel.mean()), float((Lc - Lt).abs().mean())
def evaluate(bld, recs, kind):
    out = []
    with torch.no_grad():
        for rec in recs:
            for i, li in enumerate(FULL): _, r, l = loss_layer(bld, i, rec['layers'][li], rec, kind); out.append((r, l))
    return float(np.mean([x[0] for x in out])), float(np.mean([x[1] for x in out]))
rows = []
for fi, test in enumerate(folds):
    train = [v for v in sum(folds, []) if v not in test]
    load = lambda vs: [torch.load(f'results/cdata/{v}.pt', weights_only=False) for v in vs if os.path.exists(f'results/cdata/{v}.pt')]
    random.Random(fi).shuffle(train); TRR = load(train[6:]); VAR = load(train[:6]); TER = load(test)
    print('fold', fi, 'train', len(TRR), 'val', len(VAR), 'test', len(TER), flush=True)
    torch.manual_seed(0); bld = Builder().to(DEV)
    for kind in ['fixed', 'sem']:
        r, l = evaluate(bld, TER, kind); rows.append(dict(fold=fi, builder='untrained', grouping=kind, rel_output_error=round(r, 4), abs_logmass_error=round(l, 3))); print('  untrained', kind, r, l, flush=True)
    opt = torch.optim.AdamW(bld.parameters(), lr=3e-3, weight_decay=0.0); best, bad, bst = 1e9, 0, None; t0 = time.time()
    for step in range(3000):
        rec = random.choice(TRR); kind = 'fixed' if step % 2 == 0 else 'sem'; i = random.randrange(8); L = rec['layers'][FULL[i]]
        qsel = torch.randperm(L['Q'].shape[1])[:1024].to(DEV)
        loss, r, l = loss_layer(bld, i, L, rec, kind, qsel); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(bld.parameters(), 1.0); opt.step()
        if step % 150 == 0:
            ev_ = [evaluate(bld, VAR, k) for k in ['fixed', 'sem']]; vr = np.mean([e[0] + LAM * e[1] ** 2 for e in ev_])
            print(f'  fold {fi} step {step} train rel {r:.3f} mass {l:.2f} val {vr:.4f} {time.time() - t0:.0f}s', flush=True)
            if vr < best - 1e-4: best, bad, bst = vr, 0, {k: x.detach().clone() for k, x in bld.state_dict().items()}
            else:
                bad += 1
                if bad >= 5: break
    bld.load_state_dict(bst); torch.save(bld.state_dict(), f'results/cbuilder_fold{fi}.pt')
    for kind in ['fixed', 'sem']:
        r, l = evaluate(bld, TER, kind); rows.append(dict(fold=fi, builder='trained', grouping=kind, rel_output_error=round(r, 4), abs_logmass_error=round(l, 3))); print('  trained', kind, r, l, flush=True)
    del TRR, VAR, TER
torch.save(Builder().state_dict(), 'results/cbuilder_untrained.pt')
with open('results/cbuilder_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('ALL_DONE', flush=True)
