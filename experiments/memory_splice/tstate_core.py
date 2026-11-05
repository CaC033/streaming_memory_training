"""Option B (LoRA-trained native DeltaNet state) combined with a raw detail KV store. Mode 'base' = original Qwen3.5-9B, mode 'trained' = Option B
checkpoint (LoRA on DeltaNet projections + A_log/dt_bias). 'cleared' = window chunks re-encoded from an empty state (removes everything the state carried)."""
import os, math, copy, json, numpy as np, torch
from memc3 import *
from peft import LoraConfig, get_peft_model
for n, m in lm.named_modules():
    if n.endswith('linear_attn'): m.A_log.data = m.A_log.data.float(); m.dt_bias.data = m.dt_bias.data.float()
BASEP = {n: (m.A_log.data.clone(), m.dt_bias.data.clone()) for n, m in lm.named_modules() if n.endswith('linear_attn')}
PM = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=r'.*linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)'))
_sd = torch.load(os.environ.get('TSTATE_CKPT', 'runs/b_mem/ckpt.pt'), map_location='cpu', weights_only=False)['model']
_res = PM.load_state_dict(_sd, strict=False); assert not _res.unexpected_keys, _res.unexpected_keys[:3]; PM.eval()
TRP = {n: (m.A_log.data.clone(), m.dt_bias.data.clone()) for n, m in lm.named_modules() if n.endswith('linear_attn')}
print('loaded trained-state checkpoint tensors', len(_sd), 'A_log changed', sum(int(not torch.equal(BASEP[n][0], TRP[n][0])) for n in BASEP), flush=True)
def set_mode(mode):
    if mode == 'base': PM.disable_adapter_layers(); vals = BASEP
    else: PM.enable_adapter_layers(); vals = TRP
    for n, m in lm.named_modules():
        if n.endswith('linear_attn'): m.A_log.data.copy_(vals[n][0]); m.dt_bias.data.copy_(vals[n][1])
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q, nlet=5):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    try: lg, _ = answer(S, cache, mp, q)
    finally:
        for li in FULL:
            L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
        restore(cache, st)
    return lg[:nlet].float().log_softmax(0).cpu().numpy().round(4).tolist()
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
@torch.no_grad()
def cleared_cache(S, win):
    """window chunks re-encoded from an empty recurrent state (same positions)"""
    c = fwd(S, 0, S['P'], None)
    for kk, _ in win:
        a, b = S['spans'][kk]; c = fwd(S, a, b, c, [kk]); S['VC'].pop(kk, None)
    return c
def catkv(parts):
    parts = [p for p in parts if p is not None]
    if not parts: return None
    return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
