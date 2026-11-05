"""Answer pass through one SDPA wrapper that also records the last query's attention shares on prefix / old store / recent /
evidence keys per (layer, query head) (ported from experiments/ovo_bench/m70.py attn65 + read). Call install() once before read()."""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
from .backbone import model, lm, FULL, DEV
from .passes import ST, NL, lscore, lin_states, set_lin, kv_of, set_kv

BST = {'on': False, 'lab': None, 'out': {}, 'calls': 0}
_oatt = None
def attn_shares(module, query, key, value, attention_mask, **kw):
    if not (BST['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    li = module.layer_idx; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    causal = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > nc + i, float('-inf')); m = causal[None, None]
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); BST['calls'] += 1
    lab = BST['lab'][li] if BST['lab'] is not None else None             # (Hk, nc) int8: 0 prefix, 1 old, 2 recent, +4 evidence chunk
    if lab is not None:
        ev, old, rc = [], [], []
        for g in range(Hk):
            s = (query[0, g * rep:(g + 1) * rep, -1].float() @ key[0, g].float().T) * sc_ + m[0, 0, -1].float()[None]
            a = torch.softmax(s, -1)[:, :nc]; lg = lab[g]
            ev.append((a * (lg >= 4)).sum(-1)); old.append((a * ((lg % 4) == 1)).sum(-1)); rc.append((a * ((lg % 4) == 2)).sum(-1)); del s, a
        BST['out'][li] = (torch.cat(ev), torch.cat(old), torch.cat(rc))
    return _sdpa(module, query, key, value, m, dropout=0.0, scaling=sc_, is_causal=False)
def install():
    """route every attention call through attn_shares (SDPA with explicit causal mask when BST['on'], original kernel otherwise)."""
    global _oatt
    if _oatt is None:
        _oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
        ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_shares
@torch.no_grad()
def read(cache, mp, sid, lab=None):
    """answer pass; returns option scores, attention shares {layer: [ev, old, recent] per query head}, last-token vectors."""
    assert _oatt is not None, 'call reading.install() first'
    st = lin_states(cache); orig = kv_of(cache)
    BST.update(on=True, lab=lab, out={}, calls=0); ST['cap'] = {}
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        hn = out.last_hidden_state[0, -1]; lg = lscore(hn).cpu(); assert BST['calls'] == len(FULL), BST['calls']
        Cp = ST['cap']
        vec = dict(attn=torch.stack([Cp[('attn', li)][-1] for li in FULL]).float().cpu(), block=torch.stack([Cp[('block', i)][-1] for i in range(NL)]).float().cpu(), fin=hn.float().cpu())
        sh = {k: [[round(float(t[h]), 5) for h in range(len(t))] for t in v] for k, v in BST['out'].items()}
    finally:
        BST.update(on=False, lab=None); ST['cap'] = None; set_kv(cache, orig); set_lin(cache, st)
    return lg, sh, vec
