"""Evo-1 pilot (training-free): answer-time fresh rebuild. LVBench 76 videos / 1114 q at video end, 4K window stream as lvb_store.
Selection = per-chunk later-use ranking (in-house store rule), budget N tokens split proportionally over evicted chunks (question-agnostic; budget fraction
set per video from its length). Arms: A stored KV (N = 2k/4k/8k/12k) + window + carried state; B the same 8k tokens as embeddings re-fed after the window
under the carried state (compute-matched); C zero state, prefill N embeddings at original positions + window embeddings, then the question (N = 4k/8k/12k).
Kill (pre-registered): C8k - A8k < +0.025 or CI incl 0; C8k - B8k <= 0; C8k - A2k (equal bytes) < +0.025 or CI incl 0; C12k <= C4k."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--no_full', action='store_true')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; FRACS = []; BUD = [2048, 4096, 8192, 12288]; CAPF = 0.2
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
VIS = {}
def pick(ranked, N):
    tot = sum(r['n'] for r in ranked.values()); fr = min(CAPF, N / max(tot, 1)); sel = {}
    for kk, r in ranked.items():
        m = int(round(fr * r['n']))
        if m > 0: sel[kk] = m
    return sel
def kv_store(ranked, sel):
    parts = [[(r['kv'][i][0][:, :, :sel[kk]], r['kv'][i][1][:, :, :sel[kk]]) for i in range(len(FULL))] for kk, r in sorted(ranked.items()) if kk in sel]
    return [(torch.cat([p[i][0] for p in parts], 2).to(DEV), torch.cat([p[i][1] for p in parts], 2).to(DEV)) for i in range(len(FULL))] if parts else None
def emb_of(S, kk, loc):          # input embeddings + positions of chunk kk's tokens at local indices loc (sorted), visual tokens from the vision encoder
    a, b = S['spans'][kk]; ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None])[0].clone(); m = ids == VTOK
    if m.any():
        if kk not in VIS: VIS[kk] = vis(S, kk)
        e[m] = VIS[kk].to(e.dtype)
    loc = loc.sort().values.to(DEV); return e[loc], S['pos'][:, :, a:b][:, :, loc]
def feed(cache, E_, Pp, shift=0, bs=4096):
    for i in range(0, E_.shape[0], bs):
        cache = lm(inputs_embeds=E_[None, i:i + bs], position_ids=Pp[:, :, i:i + bs] - shift, past_key_values=cache, use_cache=True).past_key_values
    return cache
def sel_embs(S, ranked, sel):
    es, ps = [], []
    for kk in sorted(sel):
        e, p = emb_of(S, kk, ranked[kk]['loc'][:sel[kk]]); es.append(e); ps.append(p)
    return (torch.cat(es), torch.cat(ps, 2)) if es else (None, None)
def win_embs(S, win):
    es, ps = [], []
    for kk, _ in win:
        a, b = S['spans'][kk]; e, p = emb_of(S, kk, torch.arange(b - a)); es.append(e); ps.append(p)
    return torch.cat(es), torch.cat(ps, 2)
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = None if args.no_full else copy.deepcopy(c0); win = []; use = {}
    store = {}; store_rand = []; ranked = {}; g = torch.Generator(device=DEV).manual_seed(0)
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]
            if cA is not None: cA = fwd(S, a, b, cA, [k])
            CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)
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
                        order = u.topk(o1 - o0).indices; top = order[:max(1, int(CAPF * (o1 - o0)))]
                        ranked[kk] = dict(n=o1 - o0, loc=top.cpu(), kv=[(cache.layers[li].keys[:, :, top + o0].cpu(), cache.layers[li].values[:, :, top + o0].cpu()) for li in FULL])
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time(); arms = {}; info = {}; VIS.clear()
        for N in BUD:
            sel = pick(ranked, N); info[N] = sum(sel.values())
            arms[f'A stored KV {N} + window + carried state'] = ('kv', kv_store(ranked, sel))
        sel8 = pick(ranked, 8192); E8, P8 = sel_embs(S, ranked, sel8); EW, PW = win_embs(S, win)
        cB = copy.deepcopy(cache); shB = int(P8[:, :, 0].min()) - (mp + 1)
        cB = feed(cB, E8, P8, shift=shB); arms['B 8192 embeddings re-fed after window under carried state'] = ('cache', cB, mp + int(E8.shape[0]))
        for N in [4096, 8192, 12288]:
            sel = pick(ranked, N); En, Pn = sel_embs(S, ranked, sel); cC = copy.deepcopy(c0)
            cC = feed(cC, En, Pn); cC = feed(cC, EW, PW); arms[f'C fresh rebuild: {N} embeddings + window'] = ('cache', cC, mp)
        cW = feed(copy.deepcopy(c0), EW, PW); arms['C fresh rebuild: window only'] = ('cache', cW, mp)
        t3 = time.time()
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, n_sel=info)
            r['res']['window only (carried state)'] = ask(S, cache, None, mp, x['question'])
            for name, arm in arms.items():
                if arm[0] == 'kv': r['res'][name] = ask(S, cache, arm[1], mp, x['question'])
                else: r['res'][name] = ask(S, arm[1], None, arm[2], x['question'])
            fo.write(json.dumps(dict(r, kind='q')) + '\n')
        mems = None; store5 = None
        fo.write(json.dumps(dict(video=v, kind='rebuild', sec_stream=round(t2 - t1, 1), sec_build_arms=round(t3 - t2, 1), sec_q=round(time.time() - t3, 1))) + '\n')
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, frames=T, sec_build=round(t1 - t0, 1), sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'build %.0fs stream %.0fs q %.0fs mem %.1fGB' % (t1 - t0, t2 - t1, time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, cA, store, store_rand, mems, S, arms, ranked; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
