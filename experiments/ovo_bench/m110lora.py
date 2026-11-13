"""ovo-110: key/value LoRA on the 6 full-attention layers (k_proj, v_proj), rank 16, alpha 16, active ONLY while a segment's 10 tokens
(<|vision_start|> + 8 soft tokens + <|vision_end|>) are written; the video stream, detail store, recent window, question tokens, DeltaNet layers,
queries, output projections and MLPs use the original weights. A: kaiming-uniform (seed 110), B = 0, so at step 0 the system equals ovo-107 bitwise
(base output + an exact zero). LoRA weights fp32; the delta is computed in fp32 and cast to the layer dtype before the add."""
import math, contextlib, torch, torch.nn as nn
LORA = {'on': False, 'mods': {}}
class KVLoRA(nn.Module):
    def __init__(s, base, r=16, alpha=16, gen=None):
        super().__init__(); s.base = base; s.r = r; s.scale = alpha / r; dev = base.weight.device
        A = torch.empty(r, base.in_features, dtype=torch.float32); bound = 1.0 / math.sqrt(base.in_features)   # = kaiming_uniform(a=sqrt(5)) bound
        A.uniform_(-bound, bound, generator=gen); s.A = nn.Parameter(A.to(dev)); s.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=dev))
    def forward(s, x):
        y = s.base(x)
        if not LORA['on']: return y
        return y + (s.scale * ((x.float() @ s.A.t()) @ s.B.t())).to(y.dtype)
def install(lm, FULL, r=16, alpha=16, seed=110):
    g = torch.Generator().manual_seed(seed)
    for li in FULL:
        at = lm.layers[li].self_attn
        for nm in ('k_proj', 'v_proj'):
            m = KVLoRA(getattr(at, nm), r, alpha, g); setattr(at, nm, m); LORA['mods'][f'{li}.{nm}'] = m
    return params()
def params(): return [p for m in LORA['mods'].values() for p in (m.A, m.B)]
def state(): return {f'lora.{k}.{w}': getattr(m, w).detach().float().cpu().clone() for k, m in LORA['mods'].items() for w in ('A', 'B')}
def load(sd):
    n = 0
    for k, m in LORA['mods'].items():
        for w in ('A', 'B'):
            key = f'lora.{k}.{w}'
            if key in sd: getattr(m, w).data.copy_(sd[key].float().to(getattr(m, w).device)); n += 1
    return n
def named_grads(): return {f'{k}.{w}': getattr(m, w).grad.detach().float().cpu().clone() if getattr(m, w).grad is not None else torch.zeros_like(getattr(m, w).detach().cpu()) for k, m in LORA['mods'].items() for w in ('A', 'B')}
@contextlib.contextmanager
def on():
    prev = LORA['on']; LORA['on'] = True
    try: yield
    finally: LORA['on'] = prev
def patch_writes(mod):
    """wrap mod.write_one (m106lib: one segment written from its snapshot) so the LoRA is active only inside it."""
    w = mod.write_one
    def write_one_lora(*a, **k):
        with on(): return w(*a, **k)
    mod.write_one = write_one_lora
