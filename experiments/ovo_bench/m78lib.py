"""ovo-78 shared code (segment-premise diagnostic): attention wrapper for reads (explicit causal mask + SDPA, as m75.attn68 without
shares), option-token spans, reads that return answer scores and option-token mean states, entry insertion, key re-rotation."""
import os, sys, math, copy, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
HL = [11, 15, 19, 23, 27]; KMAX = 32
BST = {'on': False, 'calls': 0}
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn78(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf'))[None, None]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn78
pre_q, post_q = qprefix()
INSTR = "\nAnswer with the option's letter from the given choices directly."
def opt_spans(x, sid):
    """token indices (into the answer suffix) of each option's text."""
    txt = '\n' + qtext(x) + INSTR + post_q
    enc = proc.tokenizer(txt, add_special_tokens=False, return_offsets_mapping=True)
    assert list(enc['input_ids']) == [int(t) for t in sid], 'suffix tokenisation mismatch'
    off = enc['offset_mapping']; pos = len('\n' + x['question'] + '\n'); out = []
    for L, o in zip('ABCD', x['options']):
        assert txt[pos:pos + 3] == f'{L}. ', (txt[pos:pos + 3], L)
        st, en = pos + 3, pos + 3 + len(o)
        t = [k for k, (a, b) in enumerate(off) if a < en and b > st]
        if not t: t = [k for k, (a, b) in enumerate(off) if a < en and b > pos]
        assert t; out.append(t); pos = en + 1
    return out
@torch.no_grad()
def run_ids(cache, ids, mp, cap=False):
    """text tokens ids at positions mp+1.. appended to cache (cache keeps them). Returns last_hidden_state (L, d) and captures."""
    ST['cap'] = {} if cap else None; BST.update(on=True, calls=0)
    try:
        L = len(ids); e = model.get_input_embeddings()(ids[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        assert BST['calls'] == len(FULL), BST['calls']
        return out.last_hidden_state[0], ST['cap']
    finally:
        ST['cap'] = None; BST['on'] = False
@torch.no_grad()
def read78(cache, mp, sid, tsp, state=None):
    """answer pass; cache restored. Returns letter scores (4,) and option-token mean block outputs (len(HL), 4, d) fp16."""
    st = lin_states(cache); orig = kv_of(cache)
    if state is not None: set_lin(cache, state)
    try:
        hs, C = run_ids(cache, sid, mp, cap=True); lg = lscore(hs[-1]).float().cpu()
        opt = torch.stack([torch.stack([C[('block', l)][t].float().mean(0) for t in tsp]) for l in HL]).half().cpu()
    finally:
        set_kv(cache, orig); set_lin(cache, st)
    return lg, opt
def with_entries(cache, E):
    """append entries E {li: (K, V)} (1, NKV, n, D) to every full layer; returns the original kv (caller restores)."""
    orig = kv_of(cache)
    set_kv(cache, {li: (torch.cat([orig[li][0], E[li][0].to(DEV)], 2), torch.cat([orig[li][1], E[li][1].to(DEV)], 2)) for li in FULL})
    return orig
@torch.no_grad()
def prefix_read(c0r, E, mp, sid, tsp):
    """read with context = prefix KV of c0r + entries E (None = prefix only); DeltaNet state = c0r's (prefix only)."""
    if E is None: return read78(c0r, mp, sid, tsp)
    orig = with_entries(c0r, E)
    try: return read78(c0r, mp, sid, tsp)
    finally: set_kv(c0r, orig)
def rot_keys(K, delta):
    """K (1, H, n, D) post-RoPE keys; delta (3, n) position change -> keys at old+delta (float32 math, one bf16 rounding)."""
    cos, sin = lm.rotary_emb(K.float(), delta[:, None, :].to(DEV))
    _, k = apply_rotary_pos_emb(K.float(), K.float(), cos.float(), sin.float()); return k.to(K.dtype)
