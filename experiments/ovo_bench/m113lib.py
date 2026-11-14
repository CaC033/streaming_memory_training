"""ovo-113 shared parts (validation m113v.py and LVBench m113e.py), imported after m111g (gated segment attention) is installed.
Card 2: map_soft(W, kind) = word-anchored soft tokens (results/r113/map.npz from m113prep.py): x_t = W_t - (g + sum_{s<=t} W_s) / (t + 2)
  (online mean of this stream's WeMM vectors with the training-set mean g as one prior sample, so segment 1 is not zero), y = nrm(nrm(x) @ M),
  e = mq + rbar * y (a vector at word-embedding scale near Qwen's own words), the same e in all 8 soft-token slots (section layout unchanged).
Card 5: sub_mean(E) = values minus their mean over all groups at each entry position (keys unchanged); identical groups -> values exactly 0.
Card 3: attn113 = m111g's gated attention, except when C3['W'] (query tokens x groups, fp32) is set: the section softmax is replaced by
  W[token, group] x (the model's own softmax inside each group's 10 entries). c3_weights: W = softmax(raw cos(option, group) / tau) for the
  tokens of that option's line, the mean over options for every other prompt token. opt_labels: option index per prompt token (-1 = none).
Section helpers work on (E, BZ) as returned by m104lib.sec_mean: E[li] = (K, V), each (1, NKV, G * GWS, d)."""
import numpy as np, torch, torch.nn.functional as Fn
import m90lib as _m9, m111g as MG
from m104lib import GWS, DEV, FULL, proc, model
B = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/ovo_bench'
# ---------------- card 2
MAP = {}
def load_map(path=f'{B}/results/r113/map.npz'):
    z = np.load(path); MAP.update({k: torch.from_numpy(z[k]).float().to(DEV) for k in ('Mp', 'Mr', 'mq', 'gmean')}); MAP['rbar'] = float(z['rbar'])
def map_soft(W, kind, m=8):
    W = W.float().to(DEV); n = W.shape[0]; mean = (MAP['gmean'][None] + torch.cumsum(W, 0)) / (torch.arange(n, device=DEV).float()[:, None] + 2.0)
    x = Fn.normalize(W - mean, dim=-1); y = Fn.normalize(x @ MAP['Mp' if kind == 'or' else 'Mr'], dim=-1); e = MAP['mq'][None] + MAP['rbar'] * y
    return e[:, None, :].expand(n, m, e.shape[-1]).contiguous().to(torch.bfloat16)
# ---------------- section helpers
def _g(T, G): return T[0].float().view(T.shape[1], G, GWS, T.shape[-1])
def mean_sec(SE, G):
    """per-position mean over groups of K and V put into every group (= the ovo-111 diagnosis 'mean segment' on the final groups)."""
    E, BZ = SE; out = {}
    for li, (K, V) in E.items():
        out[li] = tuple(_g(T, G).mean(1, keepdim=True).expand(-1, G, -1, -1).reshape(T.shape).to(T.dtype) for T in (K, V))
    return out, BZ
def sub_mean(SE, G):
    E, BZ = SE; out = {}
    for li, (K, V) in E.items():
        v = _g(V, G); out[li] = (K, (v - torch.div(v.sum(1, keepdim=True), torch.full_like(v[:, :1], float(G)))).reshape(V.shape).to(V.dtype))   # tensor / tensor division (IEEE-exact; tensor / python scalar multiplies by the reciprocal on CUDA)
    return out, BZ
def same_groups(SE, G, g0=0):
    """every group replaced by group g0 (smoke checks)."""
    E, BZ = SE; out = {}
    for li, (K, V) in E.items():
        out[li] = tuple(T[0].view(T.shape[1], G, GWS, T.shape[-1])[:, g0:g0 + 1].expand(-1, G, -1, -1).reshape(T.shape).contiguous() for T in (K, V))
    return out, BZ
def pick_groups(SE, G, idx):
    E, BZ = SE; idx = list(idx); out = {}
    for li, (K, V) in E.items():
        out[li] = tuple(T[0].view(T.shape[1], G, GWS, T.shape[-1])[:, idx].reshape(1, T.shape[1], len(idx) * GWS, T.shape[-1]).contiguous() for T in (K, V))
    return out, {li: torch.zeros(len(idx) * GWS, device=DEV) for li in E}
def splice_groups(SA, SB, G, idx):
    """section A with groups idx taken from section B."""
    EA, BZ = SA; EB, _ = SB; out = {}
    for li in EA:
        r = []
        for TA, TB in zip(EA[li], EB[li]):
            a = TA[0].view(TA.shape[1], G, GWS, TA.shape[-1]).clone(); a[:, list(idx)] = TB[0].view(TB.shape[1], G, GWS, TB.shape[-1])[:, list(idx)]; r.append(a.reshape(TA.shape))
        out[li] = tuple(r)
    return out, BZ
# ---------------- card 3
C3 = {'W': None}
def opt_labels(ids, n_opt):
    ids = [int(i) for i in ids]; tok = proc.tokenizer; ends = []
    for j in range(len(ids)): ends.append(len(tok.decode(ids[:j + 1])))
    text = tok.decode(ids); starts = []; pos = 0
    for i in range(n_opt):
        k = text.find('\n' + 'ABCDE'[i] + '. ', pos); assert k >= 0, (i, text[:200]); starts.append(k + 1); pos = k + 1
    spans = [(a, text.find('\n', a) if text.find('\n', a) >= 0 else len(text)) for a in starts]
    lab = np.full(len(ids), -1); b0 = 0
    for j, e in enumerate(ends):
        ov = [min(e, b) - max(b0, a) for a, b in spans]; k = int(np.argmax(ov))
        if ov[k] > 0: lab[j] = k   # the option line with the largest character overlap
        b0 = e
    assert all((lab == i).any() for i in range(n_opt)), lab
    return lab
def c3_weights(S, tau, lab):
    """S: (n_opt, G) cosines; lab: (nq,) option per token -> W (nq, G) fp32."""
    w = torch.softmax(torch.as_tensor(np.asarray(S), dtype=torch.float32, device=DEV) / tau, -1); wm = w.mean(0, keepdim=True)
    lt = torch.as_tensor(lab, device=DEV); return torch.where(lt[:, None] >= 0, w[lt.clamp(min=0)], wm.expand(len(lab), -1)).contiguous()
def attn113(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if C3['W'] is None or not (_m9.TRN['on'] and li in FULL) or _m9.TRN['bias'].get(li) is None: return MG.attnG(module, query, key, value, attention_mask, **kw)
    bz = _m9.TRN['bias'][li]; nb = bz.shape[0]; nq = query.shape[2]; nc = key.shape[2] - nq; a0 = nc - nb
    k1 = torch.cat([key[:, :, :a0], key[:, :, nc:]], 2); v1 = torch.cat([value[:, :, :a0], value[:, :, nc:]], 2)
    sv = _m9.TRN['bias']; _m9.TRN['bias'] = {}
    try: o1, _ = MG._path1(module, query, k1, v1, attention_mask, **kw)
    finally: _m9.TRN['bias'] = sv
    sc_ = kw.get('scaling', getattr(module, 'scaling', None)); Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk; G = nb // GWS
    W = C3['W']; assert W.shape == (nq, G), (W.shape, nq, G)
    s = torch.matmul(query[0].view(Hk, rep, nq, d), key[0, :, a0:nc][:, None].transpose(-1, -2)).float() * sc_ + bz.float()
    p = (torch.softmax(s.view(Hk, rep, nq, G, GWS), -1) * W[None, None, :, :, None]).view(Hk, rep, nq, nb)
    o2 = torch.matmul(p.to(value.dtype), value[0, :, a0:nc][:, None]).reshape(Hq, nq, d).transpose(0, 1)[None]
    g = MG.GATE['g'][FULL.index(li)]
    return o1 + (g.view(1, 1, Hq, 1) * o2.float()).to(o1.dtype), None
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn113
def cosm(A, Bm):
    A = np.asarray(A, np.float64); Bm = np.asarray(Bm, np.float64)
    return (A / np.linalg.norm(A, axis=-1, keepdims=True)) @ (Bm / np.linalg.norm(Bm, axis=-1, keepdims=True)).T
