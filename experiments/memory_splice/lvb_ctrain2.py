"""Stage 5b. Coarse tokens as content clusters, not averages.
Per layer and kv head: M_g = clip(round(n_g / TOK_PER), 4, 64) probes active for a group with n_g evicted tokens (probe m active if m < M_g),
each probe pools keys/values of the group by softmax(probe . key / tau) (online-computable).
Losses: (1) reconstruction (main): every member key/value must be close to its best-matching coarse token (soft-min over coarse tokens, keys and
values, cosine) -> probes become cluster centres; (2) attention-output fidelity for sampled queries (as before, weight 0.5); (3) log-mass.
Residual per member = 1 - max cosine(member value, coarse values) * 1 - max cosine(member key, coarse keys): detail tokens are those the coarse set
does not cover. Saved builders: results/cbuilder2_fold{f}.pt. Reports reconstruction and attention errors on held-out videos."""
import os, glob, json, math, random, time, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEV = 'cuda'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]; MMAX = 64; MMIN = 4; TOK_PER = 100; W_ATT = 0.5; W_MASS = 0.1
folds = json.load(open('results/lab3_folds.json'))['folds']
def n_probes(counts): return torch.clamp(torch.round(counts.float() / TOK_PER), MMIN, MMAX).long()
class Builder(nn.Module):
    def __init__(s, M=MMAX, d=256, nh=4, nl=8):
        super().__init__(); g = torch.Generator().manual_seed(0)
        s.P = nn.Parameter(torch.randn(nl, nh, M, d, generator=g)); s.a = nn.Parameter(torch.full((nl, nh, M), -4.0)); s.off = nn.Parameter(torch.zeros(nl, nh, M, d)); s.logtau = nn.Parameter(torch.zeros(nl))
    def coarse(s, i, K, V, grp, counts):
        nh, n, d = K.shape; G = int(counts.numel()); Mg = n_probes(counts)                        # (G,)
        active = (torch.arange(MMAX, device=K.device).view(1, MMAX) < Mg.view(G, 1))                 # (G, M)
        z = torch.einsum('hnd,hmd->hnm', K.float(), s.P[i]) / math.sqrt(d) / s.logtau[i].exp(); idx = grp.view(1, n, 1).expand(nh, n, MMAX)
        mx = torch.full((nh, G, MMAX), -1e30, device=K.device).scatter_reduce(1, idx, z, 'amax', include_self=True)
        w = (z - mx.gather(1, idx)).exp(); sw = torch.zeros(nh, G, MMAX, device=K.device).scatter_add(1, idx, w)
        wk = torch.zeros(nh, G, MMAX, d, device=K.device).index_add_(1, grp, w.unsqueeze(-1) * K.float().unsqueeze(2))
        wv = torch.zeros(nh, G, MMAX, d, device=K.device).index_add_(1, grp, w.unsqueeze(-1) * V.float().unsqueeze(2))
        kb = wk / sw.unsqueeze(-1).clamp(min=1e-20); vb = wv / sw.unsqueeze(-1).clamp(min=1e-20)
        sc = 1 + F.softplus(s.a[i]).unsqueeze(1) * (counts.float().clamp(min=1) / Mg.float()).log().clamp(min=0).view(1, G, 1)
        kc = kb * sc.unsqueeze(-1) + s.off[i].unsqueeze(1)
        valid = (active & (counts > 0).view(G, 1)).reshape(-1)
        return kc.reshape(nh, G * MMAX, d), vb.reshape(nh, G * MMAX, d), kb.reshape(nh, G * MMAX, d), valid, grp
def recon(kb, vb, valid, K, V, grp):
    """per member: soft-min cosine distance to the coarse tokens of its own group (keys and values); returns loss and per-member residual"""
    nh, n, d = K.shape; G = kb.shape[1] // MMAX
    kbn = F.normalize(kb.view(nh, G, MMAX, d), dim=-1); vbn = F.normalize(vb.view(nh, G, MMAX, d), dim=-1); va = valid.view(G, MMAX)
    Kn = F.normalize(K.float(), dim=-1); Vn = F.normalize(V.float(), dim=-1)
    ck = torch.einsum('hnd,hnmd->hnm', Kn, kbn[:, grp]); cv = torch.einsum('hnd,hnmd->hnm', Vn, vbn[:, grp])      # (nh, n, M)
    mask = va[grp].unsqueeze(0); ck = ck.masked_fill(~mask, -2); cv = cv.masked_fill(~mask, -2)
    sim = 0.5 * (ck + cv); soft = (sim * 20).logsumexp(-1) / 20          # soft max similarity
    loss = (1 - soft).mean(); resid = (1 - sim.max(-1).values).mean(0)    # (n,) averaged over heads
    return loss, resid
def layer_losses(bld, i, L, rec, kind, qsel=None):
    K, V = L['K'].to(DEV), L['V'].to(DEV); grp = rec['grp_' + kind].to(DEV); cnt = rec['count_' + kind].to(DEV)
    kc, vc, kb, valid, _ = bld.coarse(i, K, V, grp, cnt); lrec, resid = recon(kb, vc, valid, K, V, grp)
    Q = L['Q'].to(DEV); O = L['O'].to(DEV).float(); Lt = L['L'].to(DEV)
    if qsel is not None: Q, O, Lt = Q[:, qsel], O[:, qsel], Lt[:, qsel]
    rep = Q.shape[0] // kc.shape[0]; kcr = kc.repeat_interleave(rep, 0); vcr = vc.repeat_interleave(rep, 0)
    lg = torch.einsum('hqd,hcd->hqc', Q.float(), kcr) / 16.0; lg = lg.masked_fill(~valid.view(1, 1, -1), -1e30)
    Lc = torch.logsumexp(lg, -1); Oc = torch.einsum('hqc,hcd->hqd', lg.softmax(-1), vcr)
    rel = ((Oc - O) ** 2).sum(-1) / (O ** 2).sum(-1).clamp(min=1e-6)
    return lrec + W_ATT * rel.mean() + W_MASS * ((Lc - Lt) ** 2).mean(), dict(recon=float(lrec), att_rel=float(rel.mean()), mass=float((Lc - Lt).abs().mean()), n_coarse=int(valid.sum()), n_members=int(rec['n_members']))
def evaluate(bld, recs, kind):
    acc = {}
    with torch.no_grad():
        for rec in recs:
            for i, li in enumerate(FULL):
                _, d = layer_losses(bld, i, rec['layers'][li], rec, kind)
                for k, v in d.items(): acc.setdefault(k, []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items()}
rows = []
for fi, test in enumerate(folds):
    train = [v for v in sum(folds, []) if v not in test]
    load = lambda vs: [torch.load(f'results/cdata/{v}.pt', weights_only=False) for v in vs if os.path.exists(f'results/cdata/{v}.pt')]
    random.Random(fi).shuffle(train); TRR = load(train[6:]); VAR = load(train[:6]); TER = load(test); print('fold', fi, len(TRR), len(VAR), len(TER), flush=True)
    torch.manual_seed(0); bld = Builder().to(DEV)
    for kind in ['fixed', 'sem']:
        d = evaluate(bld, TER, kind); rows.append(dict(fold=fi, builder='untrained', grouping=kind, **{k: round(v, 4) for k, v in d.items()})); print('  untrained', kind, d, flush=True)
    opt = torch.optim.AdamW(bld.parameters(), lr=3e-3); best, bad, bst = 1e9, 0, None; t0 = time.time()
    for step in range(4000):
        rec = random.choice(TRR); kind = 'fixed' if step % 2 == 0 else 'sem'; i = random.randrange(8); L = rec['layers'][FULL[i]]
        loss, d = layer_losses(bld, i, L, rec, kind, torch.randperm(L['Q'].shape[1])[:1024].to(DEV)); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(bld.parameters(), 1.0); opt.step()
        if step % 200 == 0:
            ev = [evaluate(bld, VAR, k) for k in ['fixed', 'sem']]; vr = float(np.mean([e['recon'] + W_ATT * e['att_rel'] + W_MASS * e['mass'] ** 2 for e in ev]))
            print(f"  fold {fi} step {step} recon {d['recon']:.3f} att {d['att_rel']:.3f} mass {d['mass']:.2f} val {vr:.4f} {time.time() - t0:.0f}s", flush=True)
            if vr < best - 1e-4: best, bad, bst = vr, 0, {k: x.detach().clone() for k, x in bld.state_dict().items()}
            else:
                bad += 1
                if bad >= 5: break
    bld.load_state_dict(bst); torch.save(bld.state_dict(), f'results/cbuilder2_fold{fi}.pt')
    for kind in ['fixed', 'sem']:
        d = evaluate(bld, TER, kind); rows.append(dict(fold=fi, builder='trained (reconstruction)', grouping=kind, **{k: round(v, 4) for k, v in d.items()})); print('  trained', kind, d, flush=True)
    del TRR, VAR, TER
with open('results/cbuilder2_summary.csv', 'w') as fo:
    w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('ALL_DONE', flush=True)
