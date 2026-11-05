"""Frozen Qwen3.5-9B backbone (ported unchanged from experiments/memory_splice/memc.py + memc3.py; trained-writer code left in the archive).

Loads the model at import time. Exposes: model, proc, lm, LT, FULL, LIN, VTOK, LET, LETTERS, DEV, CAP,
build_gpu, vis, fwd, maxpos, answer, set_mem, strip_mem, keep_recent, apply_keep, queries, attn_out, apply_rotary_pos_emb.

Two behaviour changes vs stock transformers 5.5.4, both required for correct streaming:
  1. Gated DeltaNet forward continues recurrent + conv state across multi-token chunks (stock code resets them).
  2. A pre-hook on every full-attention layer captures its input hidden states when CAP['on'] is True.
Env MEMC_DEVMAP=balanced splits layers over all visible GPUs (full KV on videos > ~4,400 s).
"""
import os, json, math, copy, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
from . import paths

LETTERS = 'ABCDE'; DEV = 'cuda'
proc = AutoProcessor.from_pretrained(paths.MODEL)
_DM = os.environ.get('MEMC_DEVMAP', 'cuda')
model = AutoModelForImageTextToText.from_pretrained(paths.MODEL, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map=_DM).eval()
for _p in model.parameters(): _p.requires_grad_(False)
lm = model.model.language_model
LT = model.config.text_config.layer_types; FULL = [i for i, t in enumerate(LT) if t == 'full_attention']
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']
VTOK = model.config.video_token_id; VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
LET = {L: sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in LETTERS}

# ---- Gated DeltaNet: continue recurrent + conv state across multi-token chunks
GDN = type(lm.layers[[i for i, t in enumerate(LT) if t == 'linear_attention'][0]].linear_attn); ORIG = GDN.forward
def gdn_forward(self, hidden_states, cache_params=None, attention_mask=None):
    B, L, _ = hidden_states.shape
    if not (cache_params is not None and cache_params.has_previous_state(self.layer_idx) and L > 1):
        return ORIG(self, hidden_states, cache_params=cache_params, attention_mask=attention_mask)
    layer = cache_params.layers[self.layer_idx]; Kc = self.conv_kernel_size
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
    z = self.in_proj_z(hidden_states).reshape(B, L, -1, self.head_v_dim)
    b = self.in_proj_b(hidden_states); a = self.in_proj_a(hidden_states)
    xin = torch.cat([layer.conv_states[..., 1:].to(mixed.dtype), mixed], -1)
    layer.conv_states = xin[..., -Kc:].detach().to(layer.conv_states.dtype).clone()
    mixed = F.silu(self.conv1d(xin)[..., Kc - 1:Kc - 1 + L]).transpose(1, 2)
    q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(B, L, -1, self.head_k_dim); k = k.reshape(B, L, -1, self.head_k_dim); v = v.reshape(B, L, -1, self.head_v_dim)
    beta = b.sigmoid(); g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        q = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2); k = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
    o, last = self.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=layer.recurrent_states.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    cache_params.update_recurrent_state(last.detach(), self.layer_idx)
    o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, L, -1)
    return self.out_proj(o)
GDN.forward = gdn_forward

# ---- capture inputs of full-attention layers (post input_layernorm hidden states)
CAP = {'on': False, 'H': {}}
def _pre(mod, args, kwargs):
    if CAP['on']: CAP['H'][mod.layer_idx] = kwargs['hidden_states'][0].detach()
for li in FULL: lm.layers[li].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)

def build_gpu(B):
    """B = dict(inp=processor output, post=template suffix, nchunks, ev, ev_chunks) -> S: ids, 3-D rope positions, per-chunk token spans, prefix length P."""
    inp = B['inp']; ids = inp['input_ids'][0]
    pos, _ = model.model.get_rope_index(inp['input_ids'].to(DEV), inp['mm_token_type_ids'].to(DEV), None, inp['video_grid_thw'].to(DEV), attention_mask=inp['attention_mask'].to(DEV))
    vend = (ids == VEND).nonzero().squeeze(1).tolist(); grid = inp['video_grid_thw']
    ends, j = [], 0
    for g in grid: j += int(g[0]); ends.append(vend[j - 1])
    P = int((ids == VSTART).nonzero()[0])
    while P > 0 and '<' not in proc.tokenizer.decode([int(ids[P - 1])]): P -= 1
    P -= 1
    spans = [(P if k == 0 else ends[k - 1] + 1, ends[k] + 1) for k in range(B['nchunks'])]
    return dict(ids=ids.to(DEV), pos=pos, spans=spans, P=P, pv=inp['pixel_values_videos'], grid=grid, offs=np.cumsum([0] + grid.prod(-1).tolist()),
                post=B['post'], ev=B['ev'], ev_chunks=B['ev_chunks'], VC={})
def vis(S, k):
    if k not in S['VC']:
        pv = S['pv'][S['offs'][k]:S['offs'][k + 1]].to(DEV)
        with torch.no_grad(): vo = model.model.get_video_features(pv, S['grid'][k:k + 1].to(DEV), return_dict=True)
        S['VC'][k] = torch.cat(list(vo.pooler_output), 0).to(torch.bfloat16)
    return S['VC'][k]
@torch.no_grad()
def fwd(S, a, b, cache, ks=()):
    """forward tokens S['ids'][a:b] (visual features of chunks ks spliced in) on cache; returns the updated cache."""
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    if m.any(): e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b], past_key_values=cache, use_cache=True).past_key_values
def maxpos(S, k): return int(S['pos'][:, :, :S['spans'][k][1]].max())
def answer(S, cache, mp, q, grad=False):
    """letter scores (logsumexp over 'X' / ' X' tokens) for question text q appended after position mp."""
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
    with torch.set_grad_enabled(grad):
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        h = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
        lg = model.lm_head(h)[0].float()
        return torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS]), h[0].float()
def set_mem(cache, mem):
    if mem is None: return 0
    for li, (K, V) in zip(FULL, mem):
        L = cache.layers[li]; L.keys = torch.cat([K, L.keys], 2); L.values = torch.cat([V, L.values], 2)
    return mem[0][0].shape[2]
def strip_mem(cache, n):
    if n == 0: return
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
def keep_recent(kept, W):
    out, tot = [], 0
    for k, n in reversed(kept):
        if out and tot + n > W: break
        out.append((k, n)); tot += n
    return out[::-1]
def apply_keep(cache, all_chunks, keep, P):
    keepset = {k for k, _ in keep}; idx = [torch.arange(0, P, device=DEV)]; off = P
    for k, n in all_chunks:
        if k in keepset: idx.append(torch.arange(off, off + n, device=DEV))
        off += n
    idx = torch.cat(idx)
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, idx]; L.values = L.values[:, :, idx]
def queries(H, li, pos_ids, n=64):
    """q for n random tokens of the current chunk at full-attention layer li (post q_norm and RoPE). Uses the global CUDA RNG."""
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]; sel = torch.randperm(L, device=DEV)[:n]
    q, _ = torch.chunk(attn.q_proj(h[sel]).view(len(sel), -1, attn.head_dim * 2), 2, dim=-1)
    q = attn.q_norm(q).transpose(0, 1)[None]
    cos, sin = lm.rotary_emb(h[None, sel], pos_ids[:, :, sel]); q, _ = apply_rotary_pos_emb(q, q, cos, sin)
    return q
def attn_out(q, K, V):
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1); V = V.repeat_interleave(rep, 1)
    a = torch.softmax((q.float() @ K.float().transpose(-1, -2)) / math.sqrt(q.shape[-1]), -1); return a @ V.float()
