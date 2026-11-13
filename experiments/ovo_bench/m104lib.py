"""ovo-104 shared code (Qwen3.5-2B via MEMC_MODEL, B1-like base as ovo-100/103, WeMM-Embedding-2B segment vectors, projector Proj100 m=8).
Vript streams (data/vript/streams.json): decode from the 2-fps transcodes; description prompt and target tokens; segment groups (as ovo-100:
section 512 entries per layer, 10 per segment = <|vision_start|> + 8 soft tokens + <|vision_end|>, smallest-summed-count adjacent merge);
masked cache = prompt prefix + recent window of every full-attention layer (detail store removed), DeltaNet state of the stream end."""
import os, sys, json, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m100lib import *
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
VD = f'{B}/data/vript'; TD4 = f'{B}/results/r104/tiles'
DESC = ('Describe what happens in this video clip in detail: the people and objects, what they do and in what order, '
        'and the setting. Write one paragraph of about 120 words.')
DP = proc.tokenizer.encode('\n' + DESC + post_q, add_special_tokens=False)
EOS = proc.tokenizer.convert_tokens_to_ids('<|im_end|>')
pq = torch.tensor(proc.tokenizer.encode(pre_q, add_special_tokens=False), device=DEV); QMP = len(pq) - 1
EV = EMB(torch.tensor([VSTART, VEND], device=DEV)).detach()
def load_streams(split=None):
    S = json.load(open(f'{VD}/streams.json')); return [o for o in S if split is None or o['split'] == split]
from vript_text import prop_trunc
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
def decode_vript(o):
    pairs = []
    for sg in o['segs']:
        vr0 = VideoReader(f"{VD}/v2/{sg['video']}.mp4", ctx=dcpu(0)); h, w = vr0[0].shape[:2]; n = len(vr0); del vr0; W, H = dims(w, h)
        vr = VideoReader(f"{VD}/v2/{sg['video']}.mp4", ctx=dcpu(0), width=W, height=H)
        idx = [min(n - 1, 2 * k + d) for k in range(sg['la'], sg['lb']) for d in (0, 1)]
        arr = np.concatenate([vr.get_batch(idx[i:i + 240]).asnumpy() for i in range(0, len(idx), 240)], 0)
        pairs += [np.ascontiguousarray(arr[2 * j:2 * j + 2]) for j in range(sg['lb'] - sg['la'])]
    assert len(pairs) == o['nC'], (len(pairs), o['nC'])
    return pairs
def groups_for(nT):
    G = []
    for t in range(nT):
        G.append([t])
        while len(G) > GMAX:
            cs = [len(G[i]) + len(G[i + 1]) for i in range(len(G) - 1)]; g_ = int(np.argmin(cs)); G[g_] = G[g_] + G[g_ + 1]; del G[g_ + 1]
    return G
def sec_mean(K_, V_, G):
    """K_[li], V_[li]: (nT, NKV, m, d) per-segment KV -> section {li: (1, NKV, len(G)*m, d)} of group means, zero bias."""
    E = {}
    for li in FULL:
        nT, NKV, m, d = K_[li].shape; A = torch.zeros(len(G), nT, device=DEV)
        for g, mem in enumerate(G): A[g, mem] = 1.0 / len(mem)
        E[li] = (torch.einsum('gn,nhmd->hgmd', A, K_[li].float()).reshape(1, NKV, len(G) * m, d).to(torch.bfloat16),
                 torch.einsum('gn,nhmd->hgmd', A, V_[li].float()).reshape(1, NKV, len(G) * m, d).to(torch.bfloat16))
    return E, {li: torch.zeros(len(G) * m, device=DEV) for li in FULL}
def masked_kv(cache, lay):
    """prompt prefix + recent window per full-attention layer (cache layout: prefix | detail store | recent window)."""
    out = {}
    for j, li in enumerate(FULL):
        K, V = cache.layers[li].keys, cache.layers[li].values; P, no = lay[j]['P'], lay[j]['old']; assert K.shape[2] == P + no + lay[j]['rec']
        out[li] = (torch.cat([K[:, :, :P], K[:, :, P + no:]], 2), torch.cat([V[:, :, :P], V[:, :, P + no:]], 2))
    return out
def desc_ce(cache, mp, tgt, E=None, BZ=None):
    """teacher-forced mean token cross-entropy of the target description tgt (list of ids, ends with <|im_end|>) after the description prompt."""
    ids = torch.tensor(DP + tgt[:-1], device=DEV); h = qpass_seq(cache, mp, ids, E, BZ)
    lg = model.lm_head(h[len(DP) - 1:]).float(); return Fn.cross_entropy(lg, torch.tensor(tgt, device=DEV))
def vis_rms(S, n=48):
    ks = list(range(min(n, len(S['spans'])))); visb(S, ks); x = torch.cat([S['VC'].pop(k).float() for k in ks]); return float(x.pow(2).mean(-1).sqrt().mean())
