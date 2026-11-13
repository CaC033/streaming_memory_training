"""ovo-97 shared read path 'KV-only' (ovo-96 level 2), differentiable, batched.
Pass 1: prompt prefix + [<|vision_start|>, soft tokens, <|vision_end|>] per window through all 32 layers (cache on).
Then the 24 Gated DeltaNet layers' recurrent + conv states are reset to the after-prefix state; the 8 full-attention layers keep
prefix KV + the window entries' KV (graph kept, so gradients reach the projector through K/V only).
Pass 2: the rest of the sequence (description prompt + teacher tokens, or question + suffix) at positions continuing after the windows.
Returns an object shaped like a plain forward over the whole sequence (last_hidden_state, hidden_states in full-sequence coordinates)."""
import torch
from memc import lm, model, LT, DEV, VEND
LIN = [i for i, t in enumerate(LT) if t == 'linear_attention']
EMB = model.get_input_embeddings()
class _O: pass
def prefix_state(pre_ids):
    with torch.no_grad():
        ids = torch.tensor(pre_ids, device=DEV)[None]; p = torch.arange(len(pre_ids), device=DEV).view(1, 1, -1).expand(3, 1, -1)
        c = lm(input_ids=ids, position_ids=p, use_cache=True).past_key_values
        return {i: (c.layers[i].recurrent_states.detach().clone(), c.layers[i].conv_states.detach().clone()) for i in LIN}
def _emb(rows, pad):
    Lm = max(len(s) for s, _ in rows); ids = torch.full((len(rows), Lm), pad, dtype=torch.long, device=DEV)
    for i, (s, _) in enumerate(rows): ids[i, :len(s)] = torch.tensor([max(t, 0) for t in s], device=DEV)
    E = EMB(ids); out = []
    for i, (s, soft) in enumerate(rows):
        r = E[i]
        if soft is not None:
            pos = torch.tensor([k for k, t in enumerate(s) if t < 0], device=DEV); assert len(pos) == soft.shape[0]
            r = r.clone(); r[pos] = soft
        out.append(r)
    return torch.stack(out), Lm
def kv_lm(seqs, PST, pad, npre, hid=True):
    """seqs: list of (ids with -1 at soft slots, soft (n,D) or None). Split point = after the last <|vision_end|> (npre if none)."""
    n = len(seqs); L1s = [max([k + 1 for k, t in enumerate(s) if t == VEND], default=npre) for s, _ in seqs]; Lm = max(len(s) for s, _ in seqs)
    H = [None] * n; HS = [None] * n
    for L1 in sorted(set(L1s)):
        idx = [i for i in range(n) if L1s[i] == L1]; b = len(idx)
        E1, _ = _emb([(seqs[i][0][:L1], seqs[i][1]) for i in idx], pad)
        o1 = lm(inputs_embeds=E1, position_ids=torch.arange(L1, device=DEV).view(1, 1, -1).expand(3, b, -1), use_cache=True, output_hidden_states=hid)
        cache = o1.past_key_values
        for li in LIN:
            r0, c0 = PST[li]; cache.layers[li].recurrent_states = r0.expand(b, *r0.shape[1:]).clone(); cache.layers[li].conv_states = c0.expand(b, *c0.shape[1:]).clone()
        rest = [seqs[i][0][L1:] for i in idx]; E2, L2 = _emb([(r, None) for r in rest], pad)
        o2 = lm(inputs_embeds=E2, position_ids=(L1 + torch.arange(L2, device=DEV)).view(1, 1, -1).expand(3, b, -1), past_key_values=cache, use_cache=True, output_hidden_states=hid)
        for k, i in enumerate(idx):
            m = len(rest[k]); H[i] = torch.cat([o1.last_hidden_state[k], o2.last_hidden_state[k, :m]])
            if hid: HS[i] = [torch.cat([a[k], c_[k, :m]]) for a, c_ in zip(o1.hidden_states, o2.hidden_states)]
        del cache, o1, o2
    padto = lambda x: torch.cat([x, x.new_zeros(Lm - x.shape[0], *x.shape[1:])]) if x.shape[0] < Lm else x
    o = _O(); o.last_hidden_state = torch.stack([padto(h) for h in H])
    o.hidden_states = [torch.stack([padto(HS[i][l]) for i in range(n)]) for l in range(len(HS[0]))] if hid else None
    return o
_g = lm.layers[LIN[0]].linear_attn
print('GDN chunk kernel:', getattr(_g.chunk_gated_delta_rule, '__module__', '?'), _g.chunk_gated_delta_rule.__name__, '| conv1d fn:', _g.causal_conv1d_fn, flush=True)
