"""Stage 5 training. Coarse-token builder per full-attention layer and kv head: M learned probes pool a group's evicted keys/values by
softmax(probe . key / tau) (exactly computable online); coarse key = pooled key * (1 + softplus(a_m) * log n_group) + offset_m; coarse value =
pooled value. Loss per query head: relative error of the attention output over coarse tokens vs over all evicted tokens, plus lambda * squared
log-mass error. Groups: fixed 8-chunk groups and untrained-index segments (alternating). Two folds by video (results/lab3_folds.json)."""
import os, glob, json, math, random, time, csv
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
DEV = 'cuda'; FULL = [3, 7, 11, 15, 19, 23, 27, 31]; M = 16; LAM = 0.1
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
