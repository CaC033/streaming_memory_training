"""Beacon memory, step 1 (fixed 16 s chunks, one beacon set per chunk, no segmentation).
After each chunk, MB learnable beacon tokens read the current context (window + DeltaNet state) in a separate forward; LoRA is active only in
that forward and the DeltaNet state is restored afterwards, so the video stream itself is unchanged. The beacons' K/V in the 8 full-attention
layers are the chunk's whole-chunk memory; when the chunk is evicted they are appended as extra KV and read by the UNCHANGED base model."""
import os, math, copy, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from memc3 import *
from peft import LoraConfig, get_peft_model
MB = int(os.environ.get('BEACONS', '8'))
SUMP = ' In summary, this part of the video shows'
_ids = torch.tensor(proc.tokenizer.encode(SUMP, add_special_tokens=False)[-MB:], device=DEV)
BEMB = nn.Parameter(model.get_input_embeddings().weight[_ids].detach().float().clone())
BEMB0 = BEMB.detach().clone()
LORA_RE = r'.*layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))'
peft_lm = get_peft_model(lm, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=LORA_RE))
peft_lm.disable_adapter_layers()
LP = [p for n, p in peft_lm.named_parameters() if 'lora_' in n]
def lora_state(): return {n: p.detach().cpu().clone() for n, p in peft_lm.named_parameters() if 'lora_' in n}
def load_lora(st):
    with torch.no_grad():
        for n, p in peft_lm.named_parameters():
            if 'lora_' in n: p.copy_(st[n].to(p.device))
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]].detach(); L.values = L.values[:, :, :st[i]].detach()
        else: L.recurrent_states, L.conv_states = st[i]
def beacon_forward(cache, mp, grad=False, trained=True):
    """MB beacon tokens at positions mp+1.. read the current cache; returns their K/V per full-attention layer; cache restored afterwards"""
    st = snapshot(cache)
    if trained: peft_lm.enable_adapter_layers()
    try:
        with torch.set_grad_enabled(grad):
            emb = (BEMB if trained else BEMB0).to(torch.bfloat16)[None]
            p = (mp + 1 + torch.arange(MB, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            lm(inputs_embeds=emb, position_ids=p, past_key_values=cache, use_cache=True)
            kv = [(cache.layers[li].keys[:, :, -MB:], cache.layers[li].values[:, :, -MB:]) for li in FULL]
    finally:
        peft_lm.disable_adapter_layers(); restore(cache, st)
    return kv if grad else [(k.detach(), v.detach()) for k, v in kv]
def catkv(parts):
    parts = [p for p in parts if p is not None]
    if not parts: return None
    return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
def ask(S, cache, mem, mp, q, grad=False, nlet=5):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    try:
        lg, h = answer(S, cache, mp, q, grad=grad)
    finally:
        for li in FULL:
            L = cache.layers[li]; L.keys = L.keys[:, :, n:].detach(); L.values = L.values[:, :, n:].detach()
        restore(cache, st)
    return lg[:nlet], h
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
