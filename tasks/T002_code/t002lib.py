"""t002 stage-1 library: the parts of the ovo-125 'B2' code that stage-1 projector training needs, extracted from the project files
(memc.py, m38lib.py, m78lib.py, m90lib.py, m100lib.py, m104lib.py, vript_text.py, m117 definitions, m118.py, m125lib.py). Function bodies are
copied unchanged; only paths and imports differ. Nothing LoRA / LVBench / VideoMarathon-QA related is included.

What the code does (one 30-s segment):
  WeMM-Embedding-2B 2048-d segment vector -> Proj100 -> 8 soft tokens. The prompt prefix pq (chat template with TXT0) is run once through frozen
  Qwen3.5-2B -> prefix state (KV of the full-attention layers + Gated DeltaNet recurrent/conv states). The segment is written as
  <|vision_start|> + 8 soft + <|vision_end|> (10 tokens, GWS) from the prefix state at positions QMP+1 .. QMP+10 (slot 0); only those 10 K/V
  entries of the full-attention layers are kept; the DeltaNet state goes back to the prefix state. The description prompt DP is then read from
  position QMP+GWS+1 with prefix KV + the 10 entries, and the target text is teacher-forced (mean token cross-entropy).
Attention: model loaded with flash_attention_2; the full-attention layers' read passes (TRN on) use an explicit-mask attention
  (m90lib.attn90: SDPA with a float mask without grad, explicit matmul with grad at batch 1; m118.attn118: explicit matmul with grad at batch > 1).
  Writes and the prefix pass use flash attention. Gated DeltaNet: memc.py patch that continues recurrent + conv state over multi-token chunks
  (fla chunk_gated_delta_rule kernels).
Differences to the project code that do not change any number:
  - the K/V LoRA of m110lora (installed by m117 with B = 0 and switched off or exactly zero in every ovo-125 path) is not installed;
  - m111g's gated attention layer (pass-through when no section bias and no deletion mask, which is always the case here) is not installed;
  - m78lib.attn78 (pass-through unless its own flag is on, never on here) and the capture / patch forward hooks of memc / m38lib (no-ops when off)
    are not installed.
Environment: QWEN_PATH (Qwen3.5-2B dir), T002_DATA (data root: streams.json, tiles/<stream>.npz)."""
import os, sys, json, math, time, random, contextlib, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
Fn = F; F2 = F
HERE = os.path.dirname(os.path.abspath(__file__))
QWEN_PATH = os.environ['QWEN_PATH']; DATA = os.environ['T002_DATA']; TD4 = os.environ.get('T002_TILES', f'{DATA}/tiles')
JOB = os.environ.get('SLURM_JOB_ID', 'local'); NODE = os.environ.get('SLURMD_NODENAME', '')
# ---------------- model (memc.py)
DEV = 'cuda'
proc = AutoProcessor.from_pretrained(QWEN_PATH)
model = AutoModelForImageTextToText.from_pretrained(QWEN_PATH, dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map='cuda').eval()
for _p in model.parameters(): _p.requires_grad_(False)
lm = model.model.language_model
LT = model.config.text_config.layer_types; FULL = [i for i, t in enumerate(LT) if t == 'full_attention']
VEND = proc.tokenizer.convert_tokens_to_ids('<|vision_end|>'); VSTART = proc.tokenizer.convert_tokens_to_ids('<|vision_start|>')
GPU = torch.cuda.get_device_name(0)
# ---- Gated DeltaNet: continue recurrent + conv state across multi-token chunks (memc.py, unchanged)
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
# ---------------- prompt prefix and cache helpers (m38lib.py)
LIN = [i for i, t in enumerate(LT) if t != 'full_attention']; NL = len(LT)
TXT0 = 'The following is a video stream, shown in time order.'
def qprefix():
    content = [{'type': 'text', 'text': TXT0}, {'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@'); return pre, post
def lin_states(c): return {i: (c.layers[i].recurrent_states.clone(), c.layers[i].conv_states.clone()) for i in LIN}
def set_lin(c, st):
    for i, (r, cv) in st.items(): c.layers[i].recurrent_states = r.clone(); c.layers[i].conv_states = cv.clone()
def kv_of(c): return {li: (c.layers[li].keys, c.layers[li].values) for li in FULL}
def set_kv(c, kv):
    for li, (k, v) in kv.items(): c.layers[li].keys = k; c.layers[li].values = v
pre_q, post_q = qprefix()          # (m78lib.py)
# ---------------- read-pass attention of the full-attention layers (m90lib.py, unchanged)
NL8 = len(FULL); EMB = model.get_input_embeddings()
TRN = {'on': False, 'bias': {}, 'calls': 0}
_att_prev = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn90(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (TRN['on'] and li in FULL): return _att_prev(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(j > nc + i, float('-inf'))
    bz = TRN['bias'].get(li)
    if bz is not None:
        nb = bz.shape[0]; m = torch.cat([m[:, :nc - nb], m[:, nc - nb:nc] + bz.float()[None], m[:, nc:]], 1)
    TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    if torch.is_grad_enabled():      # explicit attention (SDPA mem-efficient backward fails with a float mask here); GQA without repeating K/V
        Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
        s = torch.matmul(query[0].view(Hk, rep, nq, d), key[0][:, None].transpose(-1, -2)).float() * sc_ + m
        p = torch.softmax(s, -1); del s
        o = torch.matmul(p.to(value.dtype), value[0][:, None]).reshape(1, Hq, nq, d)
        return o.transpose(1, 2).contiguous(), None
    return _sdpa(module, query, key, value, m.to(query.dtype)[None, None], dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn90
# ---------------- batched explicit attention for gradient-mode reads (m118.py attn118, unchanged except that m111g's deletion mask is gone)
_prevA = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn118(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (TRN['on'] and li in FULL and torch.is_grad_enabled() and query.shape[0] > 1 and TRN['bias'].get(li) is None): return _prevA(module, query, key, value, attention_mask, **kw)
    b, Hq, nq, d = query.shape; Hk, nk = key.shape[1], key.shape[2]; nc = nk - nq; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(j > nc + i, float('-inf'))
    TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    s = torch.matmul(query.view(b, Hk, rep, nq, d), key[:, :, None].transpose(-1, -2)).float() * sc_ + m
    p = torch.softmax(s, -1); del s
    o = torch.matmul(p.to(value.dtype), value[:, :, None]).reshape(b, Hq, nq, d)
    return o.transpose(1, 2).contiguous(), None
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn118
# ---------------- projector (m100lib.py, unchanged)
HID = model.config.text_config.hidden_size
class Proj100(nn.Module):
    """WeMM vector (din) -> 2-layer MLP -> m soft tokens in the Qwen hidden size, rescaled to the visual-token RMS (scale) x learned gain."""
    def __init__(s, scale, m=8, din=2048, hid=2048, dout=None):
        super().__init__(); dout = dout or HID; s.m = m; s.dout = dout; s.ln = nn.LayerNorm(din, elementwise_affine=False); s.l1 = nn.Linear(din, hid); s.l2 = nn.Linear(hid, m * dout)
        s.gain = nn.Parameter(torch.ones(dout)); s.drop = nn.Dropout(0.1); s.scale = scale
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, s.m, s.dout)
        return (h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain).to(torch.bfloat16)
def load_proj100(path):
    ck = torch.load(path, map_location='cpu'); sc = float(ck.pop('VIS_RMS')); sd = {k: v.float() for k, v in ck.items()}
    p = Proj100(sc).to(DEV); p.load_state_dict(sd); return p
def qpass_seq(cache, mp, ids, E=None, BZ=None):
    """like m90lib.qpass but returns the final-norm hidden states of every token of ids (for teacher-forced description KL)."""
    st = lin_states(cache); orig = kv_of(cache)
    if E is not None:
        set_kv(cache, {li: (torch.cat([orig[li][0], E[li][0]], 2), torch.cat([orig[li][1], E[li][1]], 2)) for li in FULL}); TRN['bias'] = dict(BZ)
    TRN['on'] = True; TRN['calls'] = 0
    try:
        L = len(ids); e = EMB(ids[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True)
        assert TRN['calls'] == NL8, TRN['calls']; return out.last_hidden_state[0]
    finally:
        TRN['on'] = False; TRN['bias'] = {}; set_kv(cache, orig); set_lin(cache, st)
# ---------------- description prompt, prompt prefix, targets (m104lib.py, vript_text.py; unchanged)
GWS = 10
DESC = ('Describe what happens in this video clip in detail: the people and objects, what they do and in what order, '
        'and the setting. Write one paragraph of about 120 words.')
DP = proc.tokenizer.encode('\n' + DESC + post_q, add_special_tokens=False)
EOS = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
EV = EMB(torch.tensor([VSTART, VEND], device=DEV)).detach()
def load_streams(split=None):
    S = json.load(open(f'{DATA}/streams.json')); return [o for o in S if split is None or o['split'] == split]
import re
SENT = re.compile(r'(?<=[.!?])\s+')
def prop_trunc(tok, texts, budget=200):
    texts = [t.strip() for t in texts if t and t.strip()]
    if not texts: return ''
    n = [len(tok.encode(t, add_special_tokens=False)) for t in texts]; tot = sum(n)
    if tot <= budget: return ' '.join(texts)
    out = []
    for t, ni in zip(texts, n):
        a = budget * ni // tot
        if a <= 0: continue
        piece, used = [], 0
        for s in SENT.split(t):
            k = len(tok.encode((' ' if piece else '') + s, add_special_tokens=False))
            if used + k > a: break
            piece.append(s); used += k
        if not piece: piece = [tok.decode(tok.encode(t, add_special_tokens=False)[:a])]
        out.append(' '.join(piece))
    return ' '.join(out)
def target_ids(o, members, ntok=200):
    """description target of a segment group: the captions of all clips overlapping its segments (each clip once, time order), proportional
    truncation to about ntok tokens (every clip keeps its opening sentences), then <|im_end|>. One segment -> the stored o['text']."""
    if len(members) == 1: t = o['text'][members[0]]
    else:
        cl = []
        for m in members:
            for c in o['clips'][m]:
                if c not in cl: cl.append(c)
        t = prop_trunc(proc.tokenizer, cl, ntok)
    return proc.tokenizer.encode(t, add_special_tokens=False)[:ntok + 16] + [EOS]
def desc_ce(cache, mp, tgt, E=None, BZ=None):
    """teacher-forced mean token cross-entropy of the target description tgt (list of ids, ends with <|im_end|>) after the description prompt."""
    ids = torch.tensor(DP + tgt[:-1], device=DEV); h = qpass_seq(cache, mp, ids, E, BZ)
    lg = model.lm_head(h[len(DP) - 1:]).float(); return Fn.cross_entropy(lg, torch.tensor(tgt, device=DEV))
# ---------------- prefix state, batched state, one-segment write (m117 definitions; LoRA argument kept for call compatibility, no LoRA exists)
with torch.no_grad():
    c0 = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    TB = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KV0 = {li: (c0.layers[li].keys.detach().clone(), c0.layers[li].values.detach().clone()) for li in FULL}; ST0 = lin_states(c0); N0 = {li: KV0[li][0].shape[2] for li in FULL}
def reset(c): set_kv(c, {li: KV0[li] for li in FULL}); set_lin(c, ST0)
reset(c0)
def ex(t, n): return t.expand(n, *t.shape[1:]).contiguous()
def setB(n, E=None):
    """batched prefix state in TB: KV = prefix (expanded) [+ per-row segment KV E[li] (n, NKV, m, d)], DeltaNet state = prefix state."""
    set_kv(TB, {li: (ex(KV0[li][0], n), ex(KV0[li][1], n)) if E is None else (torch.cat([ex(KV0[li][0], n), E[li][0]], 2), torch.cat([ex(KV0[li][1], n), E[li][1]], 2)) for li in FULL})
    set_lin(TB, {i: (ex(r, n), ex(cv, n)) for i, (r, cv) in ST0.items()})
@torch.no_grad()
def write1(soft, j, lora=False):
    """one segment (8, D) written from the prefix state at slot j -> {li: (1, NKV, 10, d)} (m104h seg_kv for j = 0)."""
    reset(c0); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (QMP + 1 + GWS * j + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    lm(inputs_embeds=e, position_ids=p, past_key_values=c0, use_cache=True)
    E = {li: (c0.layers[li].keys[:, :, N0[li]:].clone(), c0.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}; reset(c0); return E
# ---------------- batched write with or without grad (m118.py writeX; LoRA argument kept, no LoRA exists)
def writeX(soft, slots, lora=False):
    n = soft.shape[0]; setB(n); e = torch.cat([EV[:1][None].expand(n, -1, -1), soft, EV[1:][None].expand(n, -1, -1)], 1)
    p = (QMP + 1 + GWS * torch.as_tensor(slots, device=DEV)[:, None] + torch.arange(GWS, device=DEV)[None]).view(1, n, GWS).expand(3, n, GWS)
    lm(inputs_embeds=e, position_ids=p, past_key_values=TB, use_cache=True)
    return {li: (TB.layers[li].keys[:, :, N0[li]:].clone(), TB.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
def gnorm(ps): return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) + 0.0)) if any(p.grad is not None for p in ps) else 0.0
# ---------------- batched teacher-forced CE, projector init / save (m125lib.py, unchanged)
_TID = {}
def tid(s):
    if s not in _TID: _TID[s] = proc.tokenizer.encode(s, add_special_tokens=False)
    return _TID[s]
def ceB(tgs, mp, E=None):
    b = len(tgs); idl = [DP + t[:-1] for t in tgs]; L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, E); TRN['on'] = True; TRN['bias'] = {}; TRN['calls'] = 0
    try:
        p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert TRN['calls'] == NL8, TRN['calls']
    finally: TRN['on'] = False; TRN['bias'] = {}
    hs = torch.cat([H[i, len(DP) - 1:len(t)] for i, t in enumerate(idl)]); ce = F2.cross_entropy(model.lm_head(hs).float(), torch.tensor([x for t in tgs for x in t], device=DEV), reduction='none')
    return torch.stack([c_.mean() for c_ in ce.split([len(t) for t in tgs])])
VIS_RMS = json.load(open(f'{HERE}/vis_rms.json'))['vis_rms']      # = results/r104/warm/vis_rms.json (visual-token RMS of Qwen3.5-2B, stream v0000)
def fresh_proj(seed=125):
    torch.manual_seed(seed); return Proj100(VIS_RMS).to(DEV)
def save_proj(proj, path):      # the flat format of m104h.py (loadable with m100lib.load_proj100), float32
    torch.save(dict({k: v.detach().float().cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(float(proj.scale))), path + '.tmp'); os.replace(path + '.tmp', path)
# ---------------- ovo-104's validation check: 400 groups of the validation streams, one read at a time (m118.py cap_eval; the comparison with
# ovo-104's stored reference results/r104/warm/val_final.npz is dropped, the per-group values are written next to the summary)
@torch.no_grad()
def cap_eval(tag, proj, outdir):
    fo = f'{outdir}/{tag}_cap.json'
    if os.path.exists(fo): return json.load(open(fo))
    t0 = time.time(); ST_ = [o for o in load_streams() if os.path.exists(f"{TD4}/{o['stream']}.npz")]; VA = []
    for o in ST_:
        if o['split'] != 'val': continue
        z = np.load(f"{TD4}/{o['stream']}.npz"); W = z['tile'].astype(np.float32)
        for t in range(len(W)):
            tg = target_ids(o, [t])
            if len(tg) > 8: VA.append((o['stream'], t, W[t], tg))
    random.Random(0).shuffle(VA); VA = VA[:400]
    own, oth = [], []
    for j in range(len(VA)):
        s, t, w, tg = VA[j]; k = (j + 1) % len(VA)
        while VA[k][0] == s: k = (k + 1) % len(VA)
        so = proj(torch.from_numpy(w)[None].to(DEV))[0]; sx = proj(torch.from_numpy(VA[k][2])[None].to(DEV))[0]
        reset(c0); own.append(float(desc_ce(c0, QMP + GWS, tg, write1(so, 0, True), {}))); reset(c0); oth.append(float(desc_ce(c0, QMP + GWS, tg, write1(sx, 0, True), {})))
    own, oth = np.array(own), np.array(oth); reset(c0)
    r = dict(tag=tag, n=len(own), ce_own=float(own.mean()), ce_other=float(oth.mean()), own_lt_other=int((own < oth).sum()), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB)
    os.makedirs(outdir, exist_ok=True); np.savez(f'{outdir}/{tag}_cap.npz', own=own, oth=oth, sid=np.array([v[0] for v in VA]), t=np.array([v[1] for v in VA])); json.dump(r, open(fo, 'w')); print('CAP', json.dumps(r), flush=True)
    return r
