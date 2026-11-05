"""Interpreter-2-b step 2: QA at equal bytes (1% / 2% of evicted-token KV bytes), 974 lvb_fact questions. Groups = greedy cosine > 0.7 of layer-23-input
hidden states of visual tokens within each evicted chunk; groups and tokens ranked by later-use (group use = sum of members). Arms: most-used real tokens (32 KiB each);
real representative + count (32 KiB per group); GraceKV-style de-rotated mean key with coherence-scaled count (32 KiB); second-order representative stored as
mean, spread u, mean value (48 KiB per group), read as two entries mean+u and mean-u each carrying half the count (cosh identity: matches the group mass to second order).
Kill (pre-registered): second-order - most-used tokens at 2% < +0.015, or second-order - GraceKV-style at 2% < +0.01."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--no_full', action='store_true')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _rope
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; FRACS = []; BUDS = [0.01, 0.02]; KEEPF = 0.05
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]
byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
vids = args.videos.split(':') if args.videos else sorted(byv)
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]
    chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pre, post = tmpl.split('@@Q@@')
    vids_ = [np.ascontiguousarray(arr[c]) for c in chunks]
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = proc(text=[pre], videos=vids_, video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt')
    inp = dict(inp); inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16)
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def snapshot(cache):
    st = {}
    for i, L in enumerate(cache.layers):
        if i in FULL: st[i] = L.keys.shape[2]
        else: st[i] = (L.recurrent_states.clone(), L.conv_states.clone())
    return st
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    st2 = {i: (st[i] if i not in FULL else st[i]) for i in st}; restore(cache, st2); return lg
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
import glob as _g
U974 = {json.loads(l)['uid'] for f in _g.glob('results/lvb_fact/p*.jsonl') for l in open(f) if json.loads(l).get('kind') == 'q'}
def rot(x, pos, inv=False):
    cos, sin = lm.rotary_emb(torch.zeros(1, x.shape[2], 1, device=DEV), pos)
    y, _ = _rope(x, x, cos.float(), (-sin if inv else sin).float()); return y
def group(X, tau=0.7):
    X = F.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out
def summarise(cache, o0, loc_vis, pos_vis, h23, u_vis, cap):
    """per group: use, n, real-rep KV, GraceKV-style key + coherence, second-order m and u, value mean; per layer [4,256] each"""
    G = group(h23); G = sorted(G, key=lambda g: -float(u_vis[g].sum()))[:cap]; recs = []
    Ks = [cache.layers[li].keys[:, :, o0 + loc_vis].float() for li in FULL]; Vs = [cache.layers[li].values[:, :, o0 + loc_vis].float() for li in FULL]
    Ku = [rot(k, pos_vis, inv=True) for k in Ks]
    for g in G:
        n = len(g); gm = int(g[n // 2]); pm = pos_vis[:, :, gm:gm + 1]; rep = int(g[u_vis[g].argmax()])
        r = dict(use=float(u_vis[g].sum()), n=n, rep=[], grace=[], coh=[], m=[], u=[], v=[])
        for j in range(len(FULL)):
            ku = Ku[j][0][:, g]; mu = ku.mean(1, keepdim=True); mr = rot(mu[None], pm)[0][:, 0]
            nrm = ku.norm(dim=-1).mean(1); coh = (mu[:, 0].norm(dim=-1) / nrm).clamp(1e-3, 1.0)
            if n > 1:
                C = torch.einsum('hni,hnj->hij', ku - mu, ku - mu) / n; ev, evec = torch.linalg.eigh(C); uu = ev[:, -1:].clamp(min=0).sqrt() * evec[:, :, -1]
            else: uu = torch.zeros_like(mu[:, 0])
            ur = rot(uu[None, :, None], pm)[0][:, 0]
            r['rep'].append((Ks[j][0][:, rep].half().cpu(), Vs[j][0][:, rep].half().cpu())); r['grace'].append(mr.half().cpu()); r['coh'].append(coh.cpu())
            r['m'].append(mr.half().cpu()); r['u'].append(ur.half().cpu()); r['v'].append(Vs[j][0][:, g].mean(1).half().cpu())
        recs.append(r)
    return recs
def build(entries):   # entries: list of (per-layer K [4,256], per-layer V [4,256], replicate count)
    out = []
    for j in range(len(FULL)):
        K = torch.stack([e[0][j] for e in entries for _ in range(max(1, e[2]))], 1); V = torch.stack([e[1][j] for e in entries for _ in range(max(1, e[2]))], 1)
        out.append((K[None].to(DEV, torch.bfloat16), V[None].to(DEV, torch.bfloat16)))
    return out
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = None if args.no_full else copy.deepcopy(c0); win = []; use = {}
    store = {}; store_rand = []; toks = []; grp = []; ntot = [0]; H23 = {}; g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            if cA is not None: cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            H23[k] = H[23][S['ids'][a:b] == VTOK].clone()
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a:b], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                        order = u.topk(o1 - o0).indices; nt = o1 - o0; a_, b_ = S['spans'][kk]
                        top = order[:max(1, int(KEEPF * nt))]
                        toks.append([(float(u[i]), [(cache.layers[li].keys[0, :, o0 + int(i)].half().cpu(), cache.layers[li].values[0, :, o0 + int(i)].half().cpu()) for li in FULL]) for i in top])
                        ntot[0] += nt
                        mv = S['ids'][a_:b_] == VTOK; lv = mv.nonzero().squeeze(1)
                        grp += summarise(cache, o0, lv, S['pos'][:, :, a_ + lv], H23.pop(kk), u[lv], max(1, int(0.06 * nt)))
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time(); arms = {}
        alltok = sorted([t for c in toks for t in c], key=lambda x: -x[0]); grp.sort(key=lambda r: -r['use'])
        for bf in BUDS:
            T = int(round(bf * ntot[0])); tag = f'{int(bf * 100)}%'
            arms[f'most-used tokens {tag}'] = build([([x[0] for x in t[1]], [x[1] for x in t[1]], 1) for t in alltok[:T]])
            gs = grp[:T]
            arms[f'real representative + count {tag}'] = build([([x[0] for x in g['rep']], [x[1] for x in g['rep']], g['n']) for g in gs])
            arms[f'mean key + coherence-scaled count (GraceKV-style) {tag}'] = build([(g['grace'], g['v'], int(round(g['n'] * float(g['coh'][0].mean())))) for g in gs])
            g2 = grp[:int(T / 1.5)]; ent = []
            for g in g2:
                h = max(1, int(round(g['n'] / 2)))
                ent.append(([a + b for a, b in zip(g['m'], g['u'])], g['v'], h)); ent.append(([a - b for a, b in zip(g['m'], g['u'])], g['v'], max(1, g['n'] - h)))
            arms[f'second-order representative (mean +/- spread) {tag}'] = build(ent)
        for x in byv[v]:
            if x['uid'] not in U974: continue
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={})
            r['res']['window only'] = ask(S, cache, None, mp, x['question'])
            for name, m in arms.items(): r['res'][name] = ask(S, cache, m, mp, x['question'])
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        mems = None; r_n = dict(n_tokens=ntot[0], n_groups=len(grp), mean_group=float(np.mean([g['n'] for g in grp])) if grp else 0)
        fo.write(json.dumps(dict(video=v, kind='gm', **r_n)) + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'build %.0fs stream %.0fs q %.0fs mem %.1fGB' % (t1 - t0, t2 - t1, time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, cA, store, store_rand, mems, S, toks, grp, arms; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
