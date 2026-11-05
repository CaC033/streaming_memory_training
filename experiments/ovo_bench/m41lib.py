"""ovo-41/42 (2026-11-02) helpers on top of m39lib (ovo-38/40 full-KV setup).
READ: replacement read in full-attention layers 15/19/23 at answer time only (prefill untouched):
  plain  manual softmax (sanity: equals the flash read)
  seg    segment-length-normalised sparse read: segment score = log mean exp(score) over the segment's keys; per head and query keep
         the top-K video segments (plus prefix and the question's own tokens); softmax over the kept keys only
  gate   standard read + beta * thresholded additive path: video segments (1 s) whose length-normalised score exceeds the per head/query
         quantile p pass; the path averages the passing segments' within-segment softmax reads (no competition with background mass)
splice: replace the evidence chunks' attention KV in the full cache with KV of frames encoded in a short context, re-rotated to the
        evidence positions (DeltaNet state untouched). reread: append chunks (timestamps + frames) after the context, then the question."""
import os, sys, math, time, types, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch
RL = [15, 19, 23]
EVH = [(15, 1), (15, 6), (15, 8), (15, 11), (15, 15), (19, 2), (19, 11), (19, 14)]   # ovo-38 evidence heads (question-token mean)
READ = {'mode': None}
def _custom(q, K, V, cfg, li):
    """q (1,Hq,L,d) roped; K,V (1,Hk,T,d) incl. the L suffix keys at the end. returns (1,L,Hq*d) and per-head evidence share (Hq,)."""
    Hq, L, d = q.shape[1], q.shape[2], q.shape[3]; Hk, T = K.shape[1], K.shape[2]; rep = Hq // Hk; N = T - L
    seg = cfg['seg']; ns = cfg['ns']; assert len(seg) == N
    segT = torch.cat([seg, torch.full((L,), ns + 1, dtype=torch.long, device=DEV)])           # prefix = ns, suffix = ns + 1
    nseg = torch.bincount(segT, minlength=ns + 2).float()
    evm = cfg['evmask_T'] if cfg.get('evmask_T') is not None and len(cfg['evmask_T']) == T else None
    if evm is None: evm = torch.cat([cfg['evmask'], torch.zeros(L, dtype=torch.bool, device=DEV)]); cfg['evmask_T'] = evm
    causal = torch.arange(T, device=DEV)[None] > (N + torch.arange(L, device=DEV))[:, None]
    out = torch.zeros(Hq, L, d, device=DEV); share = torch.zeros(Hq, device=DEV); mode = cfg['mode']; scale = cfg['scaling'][li]
    for g in range(Hk):
        Kg = K[0, g].float(); Vg = V[0, g]
        for q0 in range(0, L, 64):
            qq = q[0, g * rep:(g + 1) * rep, q0:q0 + 64].float(); lq = qq.shape[1]
            z = (qq @ Kg.T) * scale; z.masked_fill_(causal[None, q0:q0 + lq], float('-inf'))
            e = torch.exp(z - z.amax(-1, keepdim=True)); del z
            if mode == 'plain':
                a = e / e.sum(-1, keepdim=True); o = a.to(Vg.dtype) @ Vg; sh = a[..., evm].sum(-1)
            else:
                S = torch.zeros(rep, lq, ns + 2, device=DEV).index_add_(2, segT, e)
                sig = torch.log(S[..., :ns] + 1e-30) - torch.log(nseg[:ns].clamp_min(1))
                if mode == 'seg':
                    keep = torch.zeros(rep, lq, ns + 2, dtype=torch.bool, device=DEV); keep.scatter_(2, sig.topk(min(cfg['K'], ns), -1).indices, True)
                    keep[..., ns:] = True
                    e2 = e * keep.index_select(2, segT); a = e2 / e2.sum(-1, keepdim=True); del e2
                    o = a.to(Vg.dtype) @ Vg; sh = a[..., evm].sum(-1)
                else:   # gate
                    a = e / e.sum(-1, keepdim=True); o = (a.to(Vg.dtype) @ Vg).float()
                    thr = torch.quantile(sig, cfg['p'], dim=-1, keepdim=True); G = (sig > thr).float(); cnt = G.sum(-1, keepdim=True).clamp_min(1)
                    wseg = torch.zeros(rep, lq, ns + 2, device=DEV); wseg[..., :ns] = G / (S[..., :ns].clamp_min(1e-30) * cnt)
                    w = e * wseg.index_select(2, segT); o = o + cfg['beta'] * (w.to(Vg.dtype) @ Vg).float()
                    sh = (a[..., evm].sum(-1) + cfg['beta'] * w[..., evm].sum(-1)) / (1 + cfg['beta'] * w.sum(-1)); del w, wseg
                del S
            out[g * rep:(g + 1) * rep, q0:q0 + lq] = o.float(); share[g * rep:(g + 1) * rep] += sh.sum(-1) / L; del e, a
        del Kg
    return out.transpose(0, 1).reshape(1, L, Hq * d), share
def _mk_forward(A, li):
    orig = A.forward
    def fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kw):
        cfg = READ
        if cfg.get('mode') is None or li not in RL:
            return orig(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, **kw)
        input_shape = hidden_states.shape[:-1]; hidden_shape = (*input_shape, -1, A.head_dim)
        qs, gate = torch.chunk(A.q_proj(hidden_states).view(*input_shape, -1, A.head_dim * 2), 2, dim=-1); gate = gate.reshape(*input_shape, -1)
        qs = A.q_norm(qs.view(hidden_shape)).transpose(1, 2); ks = A.k_norm(A.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        vs = A.v_proj(hidden_states).view(hidden_shape).transpose(1, 2); cos, sin = position_embeddings
        qs, ks = apply_rotary_pos_emb(qs, ks, cos, sin)
        ks, vs = past_key_values.update(ks, vs, A.layer_idx)
        o, sh = _custom(qs, ks, vs, cfg, li); cfg.setdefault('rec', {})[li] = sh.cpu()
        o = o.to(hidden_states.dtype) * torch.sigmoid(gate)
        return A.o_proj(o), None
    return fwd
for _li in RL: lm.layers[_li].self_attn.forward = _mk_forward(lm.layers[_li].self_attn, _li)
SCALING = {li: lm.layers[li].self_attn.scaling for li in RL}
def read_pass(cache, mp, sid, mode, seg, ns, evmask, **par):
    """answer pass with the replacement read; returns apass result + evidence share per layer/head."""
    READ.clear(); READ.update(mode=mode, seg=seg, ns=ns, evmask=evmask, scaling=SCALING, **par)
    try: r = apass(cache, mp, sid, lens=True)
    finally: rec = READ.get('rec', {}); READ.clear(); READ['mode'] = None
    r['share'] = {li: rec[li].numpy() for li in RL if li in rec}
    return r
def rerope(K, p_from, p_to):
    delta = (p_to - p_from).view(3, 1, -1)
    cos, sin = lm.rotary_emb(torch.zeros(1, K.shape[2], 1, device=K.device, dtype=torch.float32), delta)
    _, Kn = apply_rotary_pos_emb(K.float(), K.float(), cos, sin); return Kn.to(K.dtype)
def short_kv(frames, ks, nC, pos_to):
    """encode chunks ks in a short context (prefix + chunks); return per-layer (K re-rotated to pos_to, V) of the chunk tokens."""
    S2 = build(frames, ks, nC); c2, _ = prefill(S2); P2 = S2['P']; E = S2['spans'][-1][1]
    assert E - P2 == pos_to.shape[1], (E - P2, pos_to.shape)
    out = {li: (rerope(c2.layers[li].keys[:, :, P2:E], S2['pos'][:, 0, P2:E], pos_to), c2.layers[li].values[:, :, P2:E].clone()) for li in FULL}
    del c2, S2; return out
def splice(cache, idx, kv):
    old = {}
    for li in FULL:
        Lr = cache.layers[li]; old[li] = (Lr.keys[:, :, idx].clone(), Lr.values[:, :, idx].clone())
        Lr.keys[:, :, idx] = kv[li][0]; Lr.values[:, :, idx] = kv[li][1]
        assert torch.equal(Lr.keys[:, :, idx[:1]], kv[li][0][:, :, :1]), 'in-place splice did not reach the cache'
    return old
def unsplice(cache, idx, old):
    for li in FULL: cache.layers[li].keys[:, :, idx] = old[li][0]; cache.layers[li].values[:, :, idx] = old[li][1]
@torch.no_grad()
def reread(cache, mp, sid, frames, ks, nC):
    """append chunks ks (their own timestamps) after the context, answer, restore. returns (apass result, seconds, appended tokens)."""
    S2 = build(frames, ks, nC); P2 = S2['P']; E = S2['spans'][-1][1]; visb(S2, list(range(len(ks))))
    ids = S2['ids'][P2:E]; emb = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    emb[0, m] = torch.cat([S2['VC'][k] for k in range(len(ks))], 0)
    pos = S2['pos'][:, :, P2:E]; pos = pos - pos[:, :, :1] + mp + 1
    st0 = lin_states(cache); n0 = {li: cache.layers[li].keys.shape[2] for li in FULL}
    torch.cuda.synchronize(); t0 = time.time()
    lm(inputs_embeds=emb, position_ids=pos, past_key_values=cache, use_cache=True)
    r = apass(cache, int(pos.max()), sid, lens=True); torch.cuda.synchronize(); dt = time.time() - t0
    for li in FULL:
        Lr = cache.layers[li]; Lr.keys = Lr.keys[:, :, :n0[li]]; Lr.values = Lr.values[:, :, :n0[li]]
    set_lin(cache, st0); del S2
    return r, dt, int(E - P2), int(m.sum())
import time
