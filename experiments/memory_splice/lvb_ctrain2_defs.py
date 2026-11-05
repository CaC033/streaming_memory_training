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
