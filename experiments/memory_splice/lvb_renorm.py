"""LVBench mechanism factorial (offline; annotated evidence; NOT a streaming method). Same stream and questions as lvb_reenc.py
(974 q, evidence <= 600 s fully evicted). Clean evidence KV = evidence chunks re-fed from the prompt-only state, original positions.
Cells: 1 whole state + window + stored KV (replicate 0.619); 3 fresh state + no window + clean KV (replicate 0.672);
A whole state + window + clean KV; B fresh state + window + clean KV; C whole state + no window + clean KV;
D previous video's final state + window + clean KV (state swap control).
Pre-registered: window-confound: if B < 3 - 0.03 (CI excl. 0) the gain needs window removal. Storyline (encode clean, answer with whole state):
kill if A - 3 < +0.01 or CI upper < +0.02, or A - 1 < +0.03. State content: if A - D < 0.01, the state is calibration, not content."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--no_full', action='store_true'); ap.add_argument('--renorm', default='none')
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'
W = args.window; CH = 16; BS = [4096, 8192]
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
    return build_gpu(dict(inp=inp, post=post, ev=(0, 1), ev_chunks=[0], nchunks=len(chunks), T=T)), T, chunks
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

def fwd_pos(S, a, b, cache, ks, shift):
    ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None]); m = ids == VTOK
    if m.any(): e[0, m] = torch.cat([vis(S, k) for k in ks], 0)
    return lm(inputs_embeds=e, position_ids=S['pos'][:, :, a:b] - shift, past_key_values=cache, use_cache=True).past_key_values
def score(S, cache, mp, q):
    return answer(S, cache, mp, q)[0][:4].log_softmax(0).cpu().numpy().round(4).tolist()
def state_of(cache, cpu=False):
    return {i: ((L.recurrent_states.cpu() if cpu else L.recurrent_states).clone(), (L.conv_states.cpu() if cpu else L.conv_states).clone()) for i, L in enumerate(cache.layers) if i not in FULL}
def set_state(cache, st):
    for i, (rs, cs) in st.items():
        L = cache.layers[i]; L.recurrent_states = rs.to(DEV).clone(); L.conv_states = cs.to(DEV).clone()
donor = None
PROF = torch.load('results/spec_profiles.pt'); GDN = [i for i in range(len(lm.layers)) if i not in FULL]
def targets(v):
    keep = [i for i, n in enumerate(PROF['names']) if n != v]
    return PROF['fresh'][keep].mean(0).to(DEV), PROF['long'][keep].mean(0).to(DEV)
def renorm(cache, mode, tf, tl):
    if mode == 'none': return
    for j, i in enumerate(GDN):
        L = cache.layers[i]; S = L.recurrent_states.float(); B, H = S.shape[:2]
        if mode == 'norm':
            fro = S.flatten(2).norm(dim=-1); tgt = tf[j].norm(dim=-1)[None]; L.recurrent_states = (S * (tgt / fro.clamp(min=1e-6))[..., None, None]).to(L.recurrent_states.dtype); continue
        U, sv, Vh = torch.linalg.svd(S, full_matrices=False); t = (tf if mode == 'fresh' else tl)[j][None]
        L.recurrent_states = (U @ torch.diag_embed(t.expand_as(sv)) @ Vh).to(L.recurrent_states.dtype)
for v in vids:
    if v in done: continue
    TF, TL = targets(v); t0 = time.time(); S, T, chunks = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    ctimes = [(c[0], c[-1] + 1) for c in chunks]
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); win = []; cpu_kv = {}
    pmax0 = int(S['pos'][:, :, :P].max())
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
            if k >= 7: renorm(cache, args.renorm, TF, TL)
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; cpu_kv[kk] = [(cache.layers[li].keys[:, :, o0:o1].cpu(), cache.layers[li].values[:, :, o0:o1].cpu()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time(); st0 = state_of(c0)
        for x in byv[v]:
            if x['b'] - x['a'] > 600: continue
            ev = [kk for kk, (s0, s1) in enumerate(ctimes) if s0 < x['b'] + 1 and s1 > x['a']]; ev_ev = [e for e in ev if e in cpu_kv]
            if not ev_ev or len(ev_ev) < len(ev): continue          # evidence fully evicted only
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, n_ev_chunks=len(ev))
            kv = [(torch.cat([cpu_kv[e][i][0] for e in ev], 2).to(DEV), torch.cat([cpu_kv[e][i][1] for e in ev], 2).to(DEV)) for i in range(len(FULL))]
            r['res']['window only'] = ask(S, cache, None, mp, q)
            r['res']['1 state + window + stored evidence KV'] = ask(S, cache, kv, mp, q)
            if donor is not None:
                cd = copy.deepcopy(cache); set_state(cd, donor)
                r['res']['D other-video state + window + stored evidence KV'] = ask(S, cd, kv, mp, q); del cd
            if args.renorm == 'none':
                p_last = maxpos(S, ev[-1]); c3 = copy.deepcopy(c0)
                for e in ev: c3 = fwd_pos(S, S['spans'][e][0], S['spans'][e][1], c3, [e], 0)
                r['res']['3 fresh state + no window + clean evidence KV'] = score(S, c3, p_last, q); del c3
            del kv
            for e in ev: S['VC'].pop(e, None)
            torch.cuda.empty_cache(); fo.write(json.dumps(dict(r, kind='q')) + '\n'); fo.flush()
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'q %.0fs mem %.1fGB' % (time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    donor = state_of(cache, cpu=True); donor_v = v
    del cache, cpu_kv, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
