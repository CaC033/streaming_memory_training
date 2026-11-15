"""T001 B1 store for a model split across CUDA devices.

Keep the selection state and RNG on CUDA:0 as in stream100. Move the indices
and query scoring to the device that holds each layer's cache.
"""

import torch

from m100lib import CAP, DEV, FACL, FULL, NL, NKVH, WN, att_, fwd, lm, queries
from memc3 import _rope


def layer_queries(hidden, layer, positions, device):
    if device == positions.device:
        return queries(hidden, layer, positions, n=128)

    attention = lm.layers[layer].self_attn
    layer_hidden = hidden[layer]
    selected = torch.randperm(len(layer_hidden), device=DEV)[:128]
    sampled = layer_hidden[selected.to(layer_hidden.device)]
    projected = attention.q_proj(sampled).view(len(selected), -1, attention.head_dim * 2)
    query, _ = torch.chunk(projected, 2, dim=-1)
    query = attention.q_norm(query).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(sampled[None].to(positions.device), positions[:, :, selected])
    query = query.to(device)
    query, _ = _rope(query, query, cos.to(device), sin.to(device))
    return query


@torch.no_grad()
def stream100(S, seed, VCc, nsched, nsec, hook=None, track=None, facl=None):
    FACL_ = facl or FACL; nstore = sum(1 for f in FACL_ if f > 0); torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            if FACL_[j] == 0: continue
            keys = cache.layers[li].keys
            q = layer_queries(H, li, S['pos'][:, :, a:b], keys.device)
            a_ = att_(q, keys)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                score = a_[:, :, ix.to(keys.device)].sum(1).view(NKV, -1, nprev).sum(1)
                ruse[j][:, mrec] += score.to(ruse[j].device)
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec)
        for f in vc: vc[f] = min(f * base, vc[f] + nf)
        ns = int(nsec[k]); carve = (NL * ns + nstore - 1) // nstore; tot = 0
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)
            f = FACL_[j]; capj = 0 if f == 0 else max(0, min(f * base, vc[f]) - carve); nc_ = ctok.shape[1]
            if nc_ > capj:
                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols.to(Lr.keys.device)[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        if hook is not None: hook(k, cache)
        btot = sum(P + len(rtok) + (min(f * base, vc[f]) if f > 0 else 0) for f in FACL_); tot += NL * ns
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
        if track is not None: track.append((dict(vc), [int(otok[j].shape[1]) for j in range(NL)], tot, btot))
    for j in range(NL): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]
    return cache, lay, st
