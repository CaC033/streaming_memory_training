"""ovo-90 shared code: splice-stream decode for long_train (NExT-QA clips), B1 stream with a carved-out segment budget (virtual base
counter: each early layer's detail capacity = min(2*base, base stream's detail count) - 2*ns, ns = segment entries per layer),
isolated segment KV (fixed stream prompt prefix + m soft tokens, no vision markers; K re-rotated to the tile's stream position),
5-letter scoring, trainable question pass (segment section appended, per-column logit bias with grad)."""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m78lib import *
import m78lib
import torch, numpy as np, torch.nn as nn, torch.nn.functional as Fn
from decord import VideoReader, cpu as dcpu
from transformers.video_utils import VideoMetadata
B = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/ovo_bench'; MS = os.environ.get('SMT_ROOT', '/data/gpfs/projects/punim2888/InteractionMEM-TTT') + '/experiments/memory_splice'   # SMT_ROOT: repo root
VID = f'{MS}/data/nextqa/NExTVideo'; NL8 = len(FULL); FAC = [2] * 4 + [0] * 4; WN = 1024; MBUD = 8192; EMB = model.get_input_embeddings()
LET5 = [sorted({proc.tokenizer.encode(L, add_special_tokens=False)[0], proc.tokenizer.encode(' ' + L, add_special_tokens=False)[0]}) for L in 'ABCDE']
def lscore5(hn):
    g = model.lm_head(hn).float(); return torch.stack([torch.logsumexp(g[..., p], -1) for p in LET5], -1)
def sid5(q):
    t = q['question'].strip().rstrip('?') + '?\n' + '\n'.join(f'{L}. {o}' for L, o in zip('ABCDE', q['options']))
    return torch.tensor(proc.tokenizer.encode('\n' + t + INSTR + post_q, add_special_tokens=False), device=DEV)
# ---------------- splice decode (per clip native aspect, dims() as the LVBench main stream; frames at local k+0, k+0.5 s)
def decode_stream(o):
    pairs = []
    for sg in o['segs']:
        vr0 = VideoReader(f"{VID}/{sg['video']}.mp4", ctx=dcpu(0)); h, w = vr0[0].shape[:2]; W, H = dims(w, h); del vr0
        vr = VideoReader(f"{VID}/{sg['video']}.mp4", ctx=dcpu(0), width=W, height=H); fps = vr.get_avg_fps(); n = len(vr)
        idx = [min(n - 1, int(round((k + d) * fps))) for k in range(sg['la'], sg['lb']) for d in (0.0, 0.5)]
        arr = np.concatenate([vr.get_batch(idx[i:i + 256]).asnumpy() for i in range(0, len(idx), 256)], 0)
        pairs += [np.ascontiguousarray(arr[2 * j:2 * j + 2]) for j in range(sg['lb'] - sg['la'])]
    assert len(pairs) == o['nC'], (len(pairs), o['nC'])
    return pairs
def build_inp_pairs(pairs):
    nC = len(pairs); content = [{'type': 'text', 'text': TXT0}] + [{'type': 'video'}] * nC + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=2 * nC + 1, fps=2.0, frames_indices=[2 * k, 2 * k + 1], duration=(2 * nC + 1) / 2.0, video_backend='decord') for k in range(nC)]
    inp = dict(proc(text=[pre], videos=pairs, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=nC, T=2 * nC, ks=list(range(nC)))
def vision_all(S, block=48):
    nC = len(S['spans']); VCc = {}
    for i0 in range(0, nC, block):
        ks = list(range(i0, min(i0 + block, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    return VCc
@torch.no_grad()
def full_encode(S, VCc, block=48):
    P = S['P']; cache = fwd(S, 0, P, None); sp = S['spans']; n = len(sp)
    for i in range(0, n, block):
        ks = list(range(i, min(i + block, n)))
        for k in ks: S['VC'][k] = VCc[k].to(DEV)
        cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks)
        for k in ks: S['VC'].pop(k, None)
    assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    return cache
# ---------------- B1 stream with carved segment budget
NKVH = {'n': None}
def att_(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
@torch.no_grad()
def stream90(S, seed, VCc, nsched, nsec, track=None, hook=None):
    """B1 (ovo-70) stream; nsec[k] = segment entries per layer after chunk k's writes (0 everywhere = base). Early-layer detail capacity
    = max(0, min(2*base, vcnt) - 2*nsec[k]); vcnt = the base stream's detail count (min(2*base, vcnt + leaving)). Asserts at every chunk
    stream entries + 8*nsec[k] <= base entries. track: list to receive per-chunk (vcnt, old counts) for the smoke check."""
    torch.manual_seed(seed)
    nC = len(S['spans']); P = S['P']; cache = fwd(S, 0, P, None); NKV = cache.layers[FULL[0]].keys.shape[1]; NKVH['n'] = NKV
    otok = [torch.zeros(NKV, 0, dtype=torch.long, device=DEV) for _ in FULL]; oscr = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    rtok = torch.zeros(0, dtype=torch.long, device=DEV); rchk = torch.zeros(0, dtype=torch.long, device=DEV); ruse = [torch.zeros(NKV, 0, device=DEV) for _ in FULL]
    st = dict(over_base_max=-10 ** 9, n_evict=0); vcnt = 0
    for k in range(nC):
        a, b = S['spans'][k]; S['VC'][k] = VCc[k].to(DEV); CAP['on'] = True; CAP['H'] = {}
        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a
        nprev = len(rtok)
        rtok = torch.cat([rtok, torch.arange(a, b, device=DEV)]); rchk = torch.cat([rchk, torch.full((L,), k, dtype=torch.long, device=DEV)])
        mrec = torch.cat([torch.ones(nprev, dtype=torch.bool, device=DEV), torch.zeros(L, dtype=torch.bool, device=DEV)])
        H = CAP['H']
        for j, li in enumerate(FULL):
            ruse[j] = torch.cat([ruse[j], torch.zeros(NKV, L, device=DEV)], 1)
            a_ = att_(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)
            if nprev:
                o = P + otok[j].shape[1]; ix = o + mrec.nonzero().squeeze(1)
                ruse[j][:, mrec] += a_[:, :, ix].sum(1).view(NKV, -1, nprev).sum(1)
            del a_
        nf = 0
        while True:
            rc = rchk[nf:]; rchunks = torch.unique(rc)
            if len(rc) <= WN or len(rchunks) <= 1: break
            kk = int(rchunks.min()); nf += int((rc == kk).sum())
        lv = rtok[:nf]; nrec = len(rtok) - nf; base = max(0, nsched[k] - P - nrec); vcnt = min(2 * base, vcnt + nf); ns = int(nsec[k]); tot = 0
        for j, li in enumerate(FULL):
            Lr = cache.layers[li]; no = otok[j].shape[1]; N_ = Lr.keys.shape[2]; assert N_ == P + no + len(rtok)
            r0 = P + no
            ctok = torch.cat([otok[j], lv[None].expand(NKV, -1)], 1); ccol = torch.cat([P + torch.arange(no, device=DEV)[None].expand(NKV, -1), (r0 + torch.arange(nf, device=DEV))[None].expand(NKV, -1)], 1)
            cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)
            capj = 0 if FAC[j] == 0 else max(0, min(FAC[j] * base, vcnt) - 2 * ns); nc_ = ctok.shape[1]
            if nc_ > capj:
                ki = cscr.topk(capj, dim=1).indices if capj > 0 else torch.zeros(NKV, 0, dtype=torch.long, device=DEV); st['n_evict'] += 1
            else: ki = torch.arange(nc_, device=DEV)[None].expand(NKV, -1)
            ki = ki.gather(1, ctok.gather(1, ki).argsort(1))
            cols = torch.cat([torch.arange(P, device=DEV)[None].expand(NKV, -1), ccol.gather(1, ki), (r0 + nf + torch.arange(nrec, device=DEV))[None].expand(NKV, -1)], 1)
            if cols.shape[1] != N_ or not bool((cols == torch.arange(N_, device=DEV)[None]).all()):
                ix = cols[None, :, :, None]
                Lr.keys = torch.gather(Lr.keys, 2, ix.expand(-1, -1, -1, Lr.keys.shape[-1])); Lr.values = torch.gather(Lr.values, 2, ix.expand(-1, -1, -1, Lr.values.shape[-1]))
            otok[j] = ctok.gather(1, ki); oscr[j] = cscr.gather(1, ki); ruse[j] = ruse[j][:, nf:]; tot += Lr.keys.shape[2]
        rtok = rtok[nf:]; rchk = rchk[nf:]
        if hook is not None: hook(k, cache)      # ovo-91: side forward from the current stream state (stream restored by the hook)
        btot = 4 * (P + vcnt + len(rtok)) + 4 * (P + len(rtok)); tot += NL8 * ns
        assert tot <= btot, ('budget', k, tot, btot); st['over_base_max'] = max(st['over_base_max'], tot - btot)
        if track is not None: track.append((vcnt, [int(otok[j].shape[1]) for j in range(4)], tot, btot))
    for j in range(NL8): assert bool((otok[j][:, 1:] > otok[j][:, :-1]).all())
    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL8)]
    return cache, lay, st
def nsec_schedule(kends, nC, m, cap):
    """segment entries per layer after each chunk: m * min(#segments written so far, cap // m)."""
    cnt = np.zeros(nC, np.int64)
    for ke in kends: cnt[ke:] += 1
    return (m * np.minimum(cnt, cap // m)).tolist()
def merge_groups(W, gmax):
    """online adjacent merge by WeMM cosine (as ovo-86/88 SegSec) on the vectors only; returns member lists in time order."""
    G = []
    for t in range(len(W)):
        G.append(dict(w=np.asarray(W[t], np.float64), m=[t]))
        while len(G) > gmax:
            Wn = np.stack([g['w'] / np.linalg.norm(g['w']) for g in G]); s = (Wn[:-1] * Wn[1:]).sum(1); g_ = int(np.argmax(s))
            a, b = G[g_], G[g_ + 1]; c1, c2 = len(a['m']), len(b['m'])
            G[g_] = dict(w=(c1 * a['w'] + c2 * b['w']) / (c1 + c2), m=a['m'] + b['m']); del G[g_ + 1]
    return [g['m'] for g in G]
# ---------------- projector (ovo-85 distill) with m output tokens
D_ = 4096
class Proj(nn.Module):
    def __init__(s, scale, m, hid=2048):
        super().__init__(); s.m = m; s.ln = nn.LayerNorm(D_, elementwise_affine=False); s.l1 = nn.Linear(D_, hid); s.l2 = nn.Linear(hid, m * D_)
        s.gain = nn.Parameter(torch.ones(D_)); s.drop = nn.Dropout(0.1); s.scale = scale
    def forward(s, x):
        h = s.l2(s.drop(Fn.gelu(s.l1(s.ln(x))))).view(-1, s.m, D_)
        return (h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt() * s.scale * s.gain).to(torch.bfloat16)
def load_proj(path, m):
    ck = torch.load(path, map_location='cpu'); sc = float(ck.pop('VIS_RMS')); sd = {k: v.float() for k, v in ck.items() if not k.startswith('head.')}
    if 'm' in sd: sd.pop('m')
    W2, b2 = sd['l2.weight'], sd['l2.bias']; m0 = W2.shape[0] // D_
    if m != m0:      # adapt the output head: tokens of the m0-token head averaged (m < m0) or repeated (m > m0)
        Wt, bt = W2.view(m0, D_, -1), b2.view(m0, D_)
        if m < m0: Wt, bt = Wt.view(m, m0 // m, D_, -1).mean(1), bt.view(m, m0 // m, D_).mean(1)
        else: Wt, bt = Wt.repeat_interleave(m // m0, 0), bt.repeat_interleave(m // m0, 0)
        sd['l2.weight'], sd['l2.bias'] = Wt.reshape(m * D_, -1).contiguous(), bt.reshape(-1).contiguous()
    p = Proj(sc, m).to(DEV); p.load_state_dict(sd); return p
# ---------------- isolated segment KV
def iso_kv(soft, pre_ids, tpos, shift=None):
    """soft (n, m, D) bf16; context = pre_ids (P tokens) + the m tokens, positions 0..P+m-1 (or +shift for the check).
    Returns {li: (K, V)} with K re-rotated so token j of segment t sits at tpos[t] + j; shapes (n, NKV, m, d)."""
    n, m = soft.shape[:2]; P = len(pre_ids)
    e = torch.cat([EMB(pre_ids)[None].expand(n, -1, -1), soft], 1)
    pos = torch.arange(P + m, device=DEV)[None].expand(n, -1)
    if shift is not None: pos = pos + shift.view(-1, 1)
    out = lm(inputs_embeds=e, position_ids=pos[None].expand(3, -1, -1), use_cache=True)
    kv = {}
    for li in FULL:
        K = out.past_key_values.layers[li].keys[:, :, P:]; V = out.past_key_values.layers[li].values[:, :, P:]
        if shift is None:
            d = (tpos.view(-1, 1) - P).expand(n, m).reshape(-1)
            Kf = K.permute(1, 0, 2, 3).reshape(1, K.shape[1], n * m, K.shape[-1])
            Kr = rot_keys(Kf, d[None].expand(3, -1)).view(K.shape[1], n, m, K.shape[-1]).permute(1, 0, 2, 3)
            kv[li] = (Kr, V)
        else: kv[li] = (K, V)
    return kv
def section(kv, groups, bvec=None):
    """group means (count-weighted = mean over member segments) -> {li: (K (1, NKV, G*m, d), V)}, per-column bias {li: (G*m,)}."""
    n, NKV, m, d = kv[FULL[0]][0].shape; G = len(groups)
    A = torch.zeros(G, n, device=DEV)
    for g, mem in enumerate(groups): A[g, mem] = 1.0 / len(mem)
    cnt = torch.tensor([math.log(len(mem)) for mem in groups], device=DEV).repeat_interleave(m)
    E, BZ = {}, {}
    for j, li in enumerate(FULL):
        K, V = kv[li]
        Kg = torch.einsum('gn,nhmd->hgmd', A, K.float()).reshape(1, NKV, G * m, d).to(torch.bfloat16)
        Vg = torch.einsum('gn,nhmd->hgmd', A, V.float()).reshape(1, NKV, G * m, d).to(torch.bfloat16)
        E[li] = (Kg, Vg); BZ[li] = cnt + (bvec[j] if bvec is not None else 0.0)
    return E, BZ
# ---------------- question pass with an optional trainable section (explicit mask + SDPA in the 8 full-attention layers)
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
    return m78lib._sdpa(module, query, key, value, m.to(query.dtype)[None, None], dropout=0.0, scaling=sc_, is_causal=False)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn90
def qpass(cache, mp, sid, E=None, BZ=None, lens=True, scorer=None):
    """answer pass with grad enabled by the caller; cache (stream snapshot) restored. Returns 5 letter scores and the block outputs of the
    8 full-attention layers (hidden_states[li+1]) at all suffix tokens."""
    st = lin_states(cache); orig = kv_of(cache)
    if E is not None:
        set_kv(cache, {li: (torch.cat([orig[li][0], E[li][0]], 2), torch.cat([orig[li][1], E[li][1]], 2)) for li in FULL}); TRN['bias'] = dict(BZ)
    TRN['on'] = True; TRN['calls'] = 0
    try:
        L = len(sid); e = EMB(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        out = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=lens)
        assert TRN['calls'] == NL8, TRN['calls']
        lg = (scorer or lscore5)(out.last_hidden_state[0, -1]); H = torch.stack([out.hidden_states[li + 1][0] for li in FULL]) if lens else None
    finally:
        TRN['on'] = False; TRN['bias'] = {}; set_kv(cache, orig); set_lin(cache, st)
    return lg, H
def hid_dist(Hs, Ht):
    """normalised squared distance, mean over the 8 layers and the suffix tokens."""
    Ht = Ht.float(); return ((Hs.float() - Ht).pow(2).sum(-1) / Ht.pow(2).sum(-1).clamp_min(1e-6)).mean()
def kl5(ls, lt): return Fn.kl_div(ls.float().log_softmax(-1), lt.float().log_softmax(-1), log_target=True, reduction='sum')
