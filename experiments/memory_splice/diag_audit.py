"""Code audit + attention diagnostics.
T1 key path: our k_proj -> k_norm -> RoPE on captured hidden states reproduces the model's cached keys (validates hooks and position convention).
T2 exact merge: combine(acc(A), acc(B)) == acc(A u B).
T3 queries(): our q equals the model's own query for the same token (recomputed from captured hidden state).
T4 query copies in tiled checkpoints: cosine similarity between a query and its copy (m64 / rec64).
T5 attention share at answer time (last question token, 8 full layers, averaged over heads): mass on memory / raw details / window+prompt,
   on interrupted splices (rec16, raw 512) and LVBench (rec16, raw 4032); also memory-token positions vs question position."""
import os, sys, json, math, copy, numpy as np, torch
sys.argv = [sys.argv[0]]
from memc4 import *
from memc4 import _att
from decord import VideoReader, cpu
torch.manual_seed(0); out = {}
# ---------- T1/T3 on one splice sample
s = json.load(open('data/interrupt_test.json'))[0]; S = build_gpu(build_cpu(s)); P = S['P']
c0 = fwd(S, 0, P, None); a_, b_ = S['spans'][0]
CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, copy.deepcopy(c0), [0]); CAP['on'] = False; H = CAP['H']
pos = S['pos'][:, :, a_:b_]; t1 = []; t3 = []
for li in FULL:
    attn = lm.layers[li].self_attn; h = H[li]; L = h.shape[0]
    k = attn.k_norm(attn.k_proj(h).view(L, -1, attn.head_dim)).transpose(0, 1)[None]; cs, sn = lm.rotary_emb(h[None], pos); _, k = apply_rotary_pos_emb(k, k, cs, sn)
    kc = cache.layers[li].keys[:, :, P:P + L] if cache.layers[li].keys.shape[2] >= P + L else None
    kc = cache.layers[li].keys[:, :, -L:]
    t1.append(float(((k.float() - kc.float()).norm() / kc.float().norm())))
    q, _ = torch.chunk(attn.q_proj(h).view(L, -1, attn.head_dim * 2), 2, dim=-1); q = attn.q_norm(q).transpose(0, 1)[None]; q, _ = apply_rotary_pos_emb(q, q, cs, sn)
    torch.manual_seed(1); qa = queries(H, li, pos, n=L)          # our function, all tokens in random order
    torch.manual_seed(1); sel = torch.randperm(L, device=DEV)[:L]
    t3.append(float(((qa.float() - q[:, :, sel].float()).norm() / q.float().norm())))
out['T1 key path relative error per layer'] = [round(x, 5) for x in t1]; out['T3 query relative error per layer'] = [round(x, 5) for x in t3]
# ---------- T2 exact merge
st = torch.load('runs/rec16/ckpt.pt', map_location='cpu', weights_only=False); w = Writer4(m=16, K=4, route='time', merge='exact').to(DEV); w.load_state_dict(st['writer'], strict=False); w.eval()
with torch.no_grad():
    H2 = {li: H[li][: H[li].shape[0] // 2] for li in FULL}; H3 = {li: H[li][H[li].shape[0] // 2:] for li in FULL}
    p1, z1 = w.compress_acc(H2); p2, z2 = w.compress_acc(H3); pm, zm = w.combine(p1, z1, p2, z2); pa, za = w.compress_acc(H)
out['T2 exact merge relative error'] = float((pm - pa).norm() / pa.norm())
# ---------- T4 tiled query copies
for name in ['m64', 'rec64']:
    Q = torch.load(f'runs/{name}/ckpt.pt', map_location='cpu', weights_only=False)['writer']['Q'].float()   # (nL, 64, r)
    sims = [float(F.cosine_similarity(Q[:, j], Q[:, j + 16 * t], dim=-1).mean()) for t in range(1, 4) for j in range(16)]
    Q0 = torch.load('runs/c6_time/ckpt.pt', map_location='cpu', weights_only=False)['writer']['Q'].float()
    out[f'T4 {name}: mean cosine(query, its copy)'] = round(float(np.mean(sims)), 4)
    out[f'T4 {name}: mean cosine(first 16, c6_time init)'] = round(float(F.cosine_similarity(Q[:, :16], Q0, dim=-1).mean()), 4)
# ---------- T5 attention share at answer time
def share(S, cache, mem, raw, mp, q):
    n_m = 0 if mem is None else mem[0][0].shape[2]; n_r = 0 if raw is None else raw[0][0].shape[2]
    c1 = copy.deepcopy(cache); set_mem(c1, catkv([mem, raw]))
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
    CAP['on'] = True; CAP['H'] = {}
    with torch.no_grad():
        e = model.get_input_embeddings()(sid[None]); pp = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=e, position_ids=pp, past_key_values=c1, use_cache=True)
    CAP['on'] = False; res = []
    for li in FULL:
        attn = lm.layers[li].self_attn; h = CAP['H'][li][-1:]
        qq, _ = torch.chunk(attn.q_proj(h).view(1, -1, attn.head_dim * 2), 2, dim=-1); qq = attn.q_norm(qq).transpose(0, 1)[None]
        cs, sn = lm.rotary_emb(h[None], pp[:, :, -1:]); qq, _ = apply_rotary_pos_emb(qq, qq, cs, sn)
        Kall = c1.layers[li].keys[:, :, :-len(sid)]; A = _att(qq, Kall)[:, 0]          # (Hq, N) attention over cached keys (question tokens excluded)
        tot = A.sum(-1).mean(); res.append([float(A[:, :n_m].sum(-1).mean() / tot), float(A[:, n_m:n_m + n_r].sum(-1).mean() / tot), float(A[:, n_m + n_r:].sum(-1).mean() / tot)])
    return np.array(res)
def run_splice(n=6):
    R = []
    for s in json.load(open('data/interrupt_test.json'))[:n]:
        S = build_gpu(build_cpu(s)); seed_of(s['qid']); stores = dict(r=RawStore(512, 'chunk'))
        with torch.no_grad():
            cache, cA, bank, mem = stream4(S, w, 4096, stores, full=False)
        mp = maxpos(S, len(S['spans']) - 1); sh = share(S, cache, mem, stores['r'].kv(), mp, s['question'])
        R.append(sh); out.setdefault('memory positions vs question position (splice)', []).append([[it['pos'] for it in bank['items']], mp])
    return np.mean(R, 0)
out['T5 splice (rec16 + raw 512): per layer [memory, raw, window] share'] = np.round(run_splice(), 4).tolist()
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; Qs = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]
dur = json.load(open(f'{E}/lvb76_durations.json')); vids = sorted({x['video'] for x in Qs}, key=lambda v: float(dur.get(v, 1e9)))[:2]
exec(open('lvb_mem.py').read().split('def snapshot')[0].split('def build_video')[1].join(['def build_video', '']) if False else '')
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr); CH = 16
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T))
R = []
for v in vids:
    S = build_video(v); seed_of(v); stores = dict(r=RawStore(4032, 'chunk'))
    with torch.no_grad(): cache, cA, bank, mem = stream4(S, w, 4096, stores, full=False)
    mp = maxpos(S, len(S['spans']) - 1)
    for x in [x for x in Qs if x['video'] == v][:4]: R.append(share(S, cache, mem, stores['r'].kv(), mp, x['question']))
    out.setdefault('memory positions vs question position (LVBench)', []).append([[it['pos'] for it in bank['items']], mp, len(S['spans'])])
out['T5 LVBench (rec16 + raw 4032, memory shown to later chunks as in training): per layer [memory, raw, window] share'] = np.round(np.mean(R, 0), 4).tolist()
json.dump(out, open('results/diag_audit.json', 'w'), indent=1); print(json.dumps(out, indent=1))
