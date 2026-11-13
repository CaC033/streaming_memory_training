"""ovo-111 shared model parts (lead 2026-11-13), imported after m106lib / m104lib (needs m90lib's question-pass attention patch).
1. Gated segment attention, in each of the 6 full-attention layers, for every query of a question pass (m90lib.TRN on; the stream and the
   segment writes never see the section): path 1 = the existing attention over [prompt prefix + detail store + recent window + own tokens]
   (the section columns cut out; the same function as the read without a section, so g = 0 gives bitwise the same output); path 2 = a separate
   softmax over the section entries only (explicit fp32 scores, zero bias of the section as before); output = path1 + g[layer, query head] *
   path2, then o_proj. g = GATE['g'] (6 x 8, fp32, parameterised directly, zero at the start).
2. Deletion of the evidence span's detail-store entries (= m111b.py, ovo-111 stage 0b): stream100b also returns each layer's kept token
   positions per KV head (otok) and the recent-window token positions; an entry is masked (-inf, per layer and KV head, explicit attention)
   when its source 1-s chunk overlaps [evidence start - pad, evidence end + pad] (pad 1 s); prompt prefix, recent window and section untouched.
HM[li]: (NKV, n_cache) bool, True = masked; empty HM = no deletion."""
import inspect, contextlib, torch, torch.nn as nn
import m90lib as _m9, m100lib as _m0
from m100lib import FULL, model, DEV
_src = inspect.getsource(_m0.stream100).replace('def stream100(', 'def stream100b(')
_old = "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]"; assert _old in _src
_src = _src.replace(_old, "lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok), otok=otok[j].clone(), rtok=rtok.clone()) for j in range(NL)]"); exec(_src, _m0.__dict__); stream100b = _m0.stream100b
HQ = model.config.text_config.num_attention_heads
GATE = {'g': nn.Parameter(torch.zeros(len(FULL), HQ, dtype=torch.float32, device=DEV)), 'probe': None}
HM = {}
_a90 = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]   # m90lib.attn90
def _path1(module, query, key, value, attention_mask, **kw):
    li = module.layer_idx
    if li not in HM: return _a90(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; dev = query.device
    i = torch.arange(nq, device=dev)[:, None]; j = torch.arange(nk, device=dev)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=dev).masked_fill(j > nc + i, float('-inf'))
    bz = _m9.TRN['bias'].get(li)
    if bz is not None:
        nb = bz.shape[0]; m = torch.cat([m[:, :nc - nb], m[:, nc - nb:nc] + bz.float()[None], m[:, nc:]], 1)
    _m9.TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk; hm = HM[li]; assert hm.shape[0] == Hk
    mh = m[None].repeat(Hk, 1, 1); mh[:, :, :hm.shape[1]] = mh[:, :, :hm.shape[1]].masked_fill(hm[:, None, :], float('-inf'))
    s = torch.matmul(query[0].view(Hk, rep, nq, d), key[0][:, None].transpose(-1, -2)).float() * sc_ + mh[:, None]
    p = torch.softmax(s, -1); del s
    o = torch.matmul(p.to(value.dtype), value[0][:, None]).reshape(1, Hq, nq, d); return o.transpose(1, 2).contiguous(), None
def attnG(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (_m9.TRN['on'] and li in FULL): return _a90(module, query, key, value, attention_mask, **kw)
    bz = _m9.TRN['bias'].get(li)
    if bz is None: return _path1(module, query, key, value, attention_mask, **kw)
    nb = bz.shape[0]; nq = query.shape[2]; nc = key.shape[2] - nq; a0 = nc - nb
    k1 = torch.cat([key[:, :, :a0], key[:, :, nc:]], 2); v1 = torch.cat([value[:, :, :a0], value[:, :, nc:]], 2)
    sv = _m9.TRN['bias']; _m9.TRN['bias'] = {}
    try: o1, _ = _path1(module, query, k1, v1, attention_mask, **kw)
    finally: _m9.TRN['bias'] = sv
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
    s = torch.matmul(query[0].view(Hk, rep, nq, d), key[0, :, a0:nc][:, None].transpose(-1, -2)).float() * sc_ + bz.float()
    p = torch.softmax(s, -1)
    if GATE['probe'] is not None: GATE['probe'][li] = p[:, :, -1].detach().float().reshape(Hq, nb).cpu()   # last query token (the one whose output gives the letter scores)
    o2 = torch.matmul(p.to(value.dtype), value[0, :, a0:nc][:, None]).reshape(Hq, nq, d).transpose(0, 1)[None]
    g = GATE['g'][FULL.index(li)]
    return o1 + (g.view(1, 1, Hq, 1) * o2.float()).to(o1.dtype), None
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attnG
def gate_state(): return {'gate.g': GATE['g'].detach().float().cpu().clone()}
def gate_load(sd):
    if 'gate.g' in sd: GATE['g'].data.copy_(sd['gate.g'].float().to(DEV)); return 1
    return 0
@contextlib.contextmanager
def deletion(hm):
    HM.clear(); HM.update(hm or {})
    try: yield
    finally: HM.clear()
def chunk_of(starts, tok): return torch.searchsorted(starts, tok, right=True) - 1
def make_hm(cache, lay, starts, a, b):
    """per (layer, KV head) mask of the detail-store entries whose source chunk k (second [k, k+1)) overlaps [a, b] (already padded) -> (hm, masked per layer (mean over heads))."""
    hm = {}; nd = []; NKV = cache.layers[FULL[0]].keys.shape[1]
    for j, li in enumerate(FULL):
        h_ = torch.zeros(NKV, cache.layers[li].keys.shape[2], dtype=torch.bool, device=DEV); P_, no = lay[j]['P'], lay[j]['old']
        if no:
            ch = chunk_of(starts, lay[j]['otok']); inw = ((ch + 1) > a) & (ch < b); h_[:, P_:P_ + no] = inw; nd.append(round(float(inw.sum(1).float().mean()), 1))
        else: nd.append(0.0)
        hm[li] = h_
    return hm, nd
def ev_window(s, q, QF, pad=1.0):
    """evidence of q (its piece of stream s) in stream seconds, padded."""
    stem = q.get('stem', s['target']); pcs = [pc for pc in s['pieces'] if pc['stem'] == stem]; assert len(pcs) == 1, (q['id'], len(pcs)); pc = pcs[0]; ev = QF[q['id']]['ev']
    return pc['off'] + ev[0] - pc['la'] - pad, pc['off'] + ev[1] - pc['la'] + pad
