"""Stage 5 evaluation on LVBench (same streaming setup as experiment A). Raw store = global top-4096 evicted tokens by later-use (equal to
online eviction at a fixed budget, since scores are fixed at eviction). Coarse tokens: per group (fixed 8-chunk groups or untrained-index
segments at 0.7) and per full-attention layer, M=16 pooled tokens from ALL evicted tokens of the group, built online with the builder trained
on the other fold (results/cbuilder_fold*.pt). Controls: untrained builder, coarse only, budget-matched raw, coarse tokens of another video."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096); ap.add_argument('--budget', type=int, default=4096)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
sys.argv = ['x']; import importlib.util
spec = importlib.util.spec_from_file_location('ctr', 'lvb_ctrain2_defs.py'); ctr = importlib.util.module_from_spec(spec); spec.loader.exec_module(ctr)
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = args.window; B = args.budget; CH = 16; GRP = 8; TAU = 0.7; MMAX = ctr.MMAX
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
folds = json.load(open('results/lab3_folds.json'))['folds']; fold_of = {v: i for i, f in enumerate(folds) for v in f}
BLD = {}
for nm, path in [('fold0', 'results/cbuilder2_fold0.pt'), ('fold1', 'results/cbuilder2_fold1.pt')]:
    b_ = ctr.Builder().to(DEV); b_.load_state_dict(torch.load(path, weights_only=False)); b_.eval(); BLD[nm] = b_
HK = {'on': False, 'h': None}
def _post7(mod, a, kw, out):
    if HK['on']: HK['h'] = lm.layers[8].input_layernorm((out[0] if isinstance(out, (tuple, list)) else out)[0]).detach()
lm.layers[7].register_forward_hook(_post7, with_kwargs=True)
TR = torch.load('results/lab/splice_train_p0.pt', weights_only=False); mu8 = torch.stack([x.float().mean(0) for r in TR for x in r['F8']]).mean(0).to(DEV); del TR
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set()
fo = open(args.out, 'a')
def build_video(v):
    vr = VideoReader(f'{E}/videos_raw/{v}.mp4', ctx=cpu(0), width=320, height=240); fps = vr.get_avg_fps(); n = len(vr)
    idx = [min(n - 1, int(round(x * fps))) for x in np.arange(0.5, n / fps, 1.0)]
    arr = np.concatenate([vr.get_batch(idx[i:i + 512]).asnumpy() for i in range(0, len(idx), 512)], 0); T = len(arr)
    chunks = [list(range(c, min(c + CH, T))) for c in range(0, T, CH)]; chunks = [c[:len(c) - len(c) % 2] for c in chunks]; chunks = [c for c in chunks if len(c) >= 2]
    content = [{'type': 'text', 'text': 'The following is a long video, shown in time order.'}] + [{'type': 'video'}] * len(chunks) + [{'type': 'text', 'text': '@@Q@@'}]
    tmpl = proc.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True, enable_thinking=False); pre, post = tmpl.split('@@Q@@')
    metas = [VideoMetadata(total_num_frames=T + 1, fps=1.0, frames_indices=c, duration=float(T + 1), video_backend='decord') for c in chunks]
    inp = dict(proc(text=[pre], videos=[np.ascontiguousarray(arr[c]) for c in chunks], video_metadata=metas, do_sample_frames=False, size={'shortest_edge': 4096, 'longest_edge': 400_000_000}, return_tensors='pt'))
    inp['pixel_values_videos'] = inp['pixel_values_videos'].to(torch.bfloat16); del arr
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T
def snapshot(cache): return {i: (L.keys.shape[2] if i in FULL else (L.recurrent_states.clone(), L.conv_states.clone())) for i, L in enumerate(cache.layers)}
def restore(cache, st):
    for i, L in enumerate(cache.layers):
        if i in FULL: L.keys = L.keys[:, :, :st[i]]; L.values = L.values[:, :, :st[i]]
        else: L.recurrent_states, L.conv_states = st[i]
def ask(S, cache, mem, mp, q):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    lg = answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    restore(cache, st); return lg
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
class Online:
    """exact streaming softmax pooling per (group, layer) for all MMAX probes; active probes decided by the final member count"""
    def __init__(s, bld): s.b = bld; s.st = {}
    @torch.no_grad()
    def add(s, g, i, K, V):
        z = torch.einsum('hnd,hmd->hnm', K.float(), s.b.P[i]) / 16.0 / s.b.logtau[i].exp(); zm = z.max(1).values
        if (g, i) not in s.st: s.st[(g, i)] = [torch.full_like(zm, -1e30), torch.zeros_like(zm), torch.zeros(*zm.shape, K.shape[2], device=DEV), torch.zeros(*zm.shape, K.shape[2], device=DEV), 0]
        mx, sw, wk, wv, n = s.st[(g, i)]; nmx = torch.maximum(mx, zm); f_old = (mx - nmx).exp(); w = (z - nmx.unsqueeze(1)).exp()
        s.st[(g, i)] = [nmx, sw * f_old + w.sum(1), wk * f_old.unsqueeze(-1) + torch.einsum('hnm,hnd->hmd', w, K.float()), wv * f_old.unsqueeze(-1) + torch.einsum('hnm,hnd->hmd', w, V.float()), n + K.shape[1]]
    @torch.no_grad()
    def group_tokens(s, g, i):
        mx, sw, wk, wv, n = s.st[(g, i)]; M = int(ctr.n_probes(torch.tensor([n]))[0])
        kb = (wk / sw.unsqueeze(-1))[:, :M]; vb = (wv / sw.unsqueeze(-1))[:, :M]
        sc = 1 + F.softplus(s.b.a[i][:, :M]) * max(0.0, math.log(max(1, n) / M))
        return kb * sc.unsqueeze(-1) + s.b.off[i][:, :M], vb, kb
    @torch.no_grad()
    def tokens(s):
        out = []
        for i in range(len(FULL)):
            ks, vs = [], []
            for (g, ii) in sorted(s.st):
                if ii != i: continue
                kc, vb, _ = s.group_tokens(g, i); ks.append(kc); vs.append(vb)
            out.append((torch.cat(ks, 1)[None].to(torch.bfloat16), torch.cat(vs, 1)[None].to(torch.bfloat16)))
        return out
    @torch.no_grad()
    def residual(s, g, K, V):
        """per-token residual of chunk tokens (list over layers of (nh, n, d)) w.r.t. the group's final coarse tokens, averaged over layers and heads"""
        r = 0
        for i in range(len(FULL)):
            _, vb, kb = s.group_tokens(g, i)
            ck = torch.einsum('hnd,hmd->hnm', F.normalize(K[i].float(), dim=-1), F.normalize(kb, dim=-1)); cv = torch.einsum('hnd,hmd->hnm', F.normalize(V[i].float(), dim=-1), F.normalize(vb, dim=-1))
            r = r + (1 - (0.5 * (ck + cv)).max(-1).values).mean(0)
        return r / len(FULL)
def catkv(a, b):
    if a is None: return b
    if b is None: return a
    return [(torch.cat([x[0], y[0]], 2), torch.cat([x[1], y[1]], 2)) for x, y in zip(a, b)]
prev_coarse = None
for v in args.videos.split(':'):
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; fb = BLD['fold%d' % fold_of[v]]
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; use = {}; cpu_kv = {}; scores = {}; segs = []; seg_of = {}
    on = {'fixed groups': Online(fb), 'segments': Online(fb)}; kv_gpu = {}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; HK['on'] = True; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; HK['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
            m = S['ids'][a:b] == VTOK; lab = F.normalize(HK['h'][m].float().mean(0) - mu8, dim=0)
            if segs:
                sims = torch.stack([F.normalize(s_, dim=0) @ lab for s_ in segs]); j = int(sims.argmax())
                if float(sims[j]) >= TAU: segs[j] += lab; seg_of[k] = j
                else: segs.append(lab.clone()); seg_of[k] = len(segs) - 1
            else: segs.append(lab.clone()); seg_of[k] = 0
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
                    if kk in {x for x, _ in keep}: continue
                    o0, o1 = pos_in[kk]; scores[kk] = use.pop(kk, torch.zeros(o1 - o0, device=DEV)).cpu()
                    cpu_kv[kk] = [(cache.layers[li].keys[:, :, o0:o1].cpu(), cache.layers[li].values[:, :, o0:o1].cpu()) for li in FULL]
                    for i, li in enumerate(FULL):
                        Kc, Vc = cache.layers[li].keys[0, :, o0:o1], cache.layers[li].values[0, :, o0:o1]
                        on['fixed groups'].add(kk // GRP, i, Kc, Vc); on['segments'].add(seg_of[kk], i, Kc, Vc)
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time(); ks = sorted(cpu_kv)
        allsc = torch.cat([scores[kk] for kk in ks]); owner = torch.cat([torch.full((len(scores[kk]),), kk) for kk in ks]); pos = torch.cat([torch.arange(len(scores[kk])) for kk in ks])
        def raw(nb):
            if nb <= 0 or len(allsc) == 0: return None
            top = allsc.topk(min(nb, len(allsc))).indices; parts = []
            for kk in ks:
                sel = pos[top[owner[top] == kk]].sort().values
                if len(sel): parts.append([(K[:, :, sel].to(DEV), V[:, :, sel].to(DEV)) for K, V in cpu_kv[kk]])
            return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
        CT = {nm: o.tokens() for nm, o in on.items()}; ncoarse = {nm: int(x[0][0].shape[2]) for nm, x in CT.items()}
        resid = {}
        for kk in ks:
            Kl = [cpu_kv[kk][i][0][0].to(DEV) for i in range(len(FULL))]; Vl = [cpu_kv[kk][i][1][0].to(DEV) for i in range(len(FULL))]
            resid[kk] = on['fixed groups'].residual(kk // GRP, Kl, Vl).cpu()
        allres = torch.cat([resid[kk] for kk in ks])
        def pick(sc_all, nb):
            if nb <= 0 or len(sc_all) == 0: return None
            top = sc_all.topk(min(nb, len(sc_all))).indices; parts = []
            for kk in ks:
                sel = pos[top[owner[top] == kk]].sort().values
                if len(sel): parts.append([(K[:, :, sel].to(DEV), V[:, :, sel].to(DEV)) for K, V in cpu_kv[kk]])
            return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
        nc = ncoarse['fixed groups']; R4 = pick(allsc, B); Rm_use = pick(allsc, B - nc); Rm_res = pick(allres, B - nc); Rres4 = pick(allres, B)
        mems = {'raw 4096 (later-use)': R4, 'raw 4096 (residual)': Rres4,
                'coarse only (fixed groups)': CT['fixed groups'], 'coarse only (segments)': CT['segments'],
                'raw 4096 (later-use) + coarse (fixed groups)': catkv(R4, CT['fixed groups']), 'raw 4096 (later-use) + coarse (segments)': catkv(R4, CT['segments']),
                'budget 4096: coarse + raw by later-use': catkv(Rm_use, CT['fixed groups']), 'budget 4096: coarse + raw by residual': catkv(Rm_res, CT['fixed groups'])}
        if prev_coarse is not None: mems['raw 4096 (later-use) + coarse of another video'] = catkv(R4, prev_coarse)
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, diag={})
            r['res']['window only'] = ask(S, cache, None, mp, x['question'])
            for nm, mem in mems.items(): r['res'][nm] = ask(S, cache, mem, mp, x['question']); r['diag'][nm] = dict(n=0 if mem is None else int(mem[0][0].shape[2]))
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        prev_coarse = CT['fixed groups']
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, coarse_tokens=ncoarse, segments=len(segs), sec_stream=round(t2 - t0, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'coarse', ncoarse, 'stream %.0fs q %.0fs' % (t2 - t0, time.time() - t2), flush=True)
    del cache, cpu_kv, mems, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
