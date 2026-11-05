"""LVBench (76 videos, 1114 MCQ), same streaming as lvb_store.py (1 fps, 16 s chunks, 320x240, 4K window + native DeltaNet state, questions at the end).
H1: B tokens chosen by the attention of the FULL-CONTEXT question (last 8 tokens at the answer position, queries from the full-KV run, per-layer token
    choice) beat full KV by > 0.02.  H2: window + whole-video state + ALL evidence KV (original positions) is within 0.02 of evidence-only (0.650), i.e.
    the evidence-only advantage comes from attention reading less, not from the clean recurrent state / short positions.
Also reproduces the old lvb_seg.py bound (window-context queries, all question tokens, one token set for all layers) for comparison."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--videos', default=''); ap.add_argument('--window', type=int, default=4096)
ap.add_argument('--no_full', action='store_true')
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

def qvecs(HQ, mp, nq_all, last=None):
    """post-norm, rotated question queries per full-attention layer; last=None -> all question tokens"""
    out = []
    for li in FULL:
        attn = lm.layers[li].self_attn; h = HQ[li] if last is None else HQ[li][-last:]; n_ = h.shape[0]
        qq, _ = torch.chunk(attn.q_proj(h).view(n_, -1, attn.head_dim * 2), 2, dim=-1); qq = attn.q_norm(qq).transpose(0, 1)[None]
        pos = (mp + 1 + torch.arange(nq_all, device=DEV))[-n_:].view(1, 1, -1).expand(3, 1, -1)
        cs, sn = lm.rotary_emb(h[None], pos); qq, _ = apply_rotary_pos_emb(qq, qq, cs, sn); out.append(qq)
    return out
def att_sum(qv, K):
    rep = qv.shape[1] // K.shape[1]; out = torch.zeros(K.shape[2], device=K.device)
    for h in range(qv.shape[1]):
        lg = (qv[0, h].float() @ K[0, h // rep].float().T) / math.sqrt(qv.shape[-1]); out += torch.softmax(lg, -1).sum(0); del lg
    return out
def kv_from(cpu_kv, sel_per_layer):
    """sel_per_layer: list over FULL layers of {chunk: LongTensor idx}; returns per-layer (K, V) on GPU"""
    out = []
    for i in range(len(FULL)):
        ks = [cpu_kv[kk][i][0][:, :, ix] for kk, ix in sorted(sel_per_layer[i].items()) if len(ix)]; vs = [cpu_kv[kk][i][1][:, :, ix] for kk, ix in sorted(sel_per_layer[i].items()) if len(ix)]
        if not ks: return None
        out.append((torch.cat(ks, 2).to(DEV), torch.cat(vs, 2).to(DEV)))
    return out
def ask_capture(S, cache, mp, q):
    st = snapshot(cache); CAP['on'] = True; CAP['H'] = {}; answer(S, cache, mp, q); CAP['on'] = False; H = CAP['H']; restore(cache, st); return H
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T, chunks = build_video(v); nC = len(S['spans']); P = S['P']; t1 = time.time()
    ctimes = [(c[0], c[-1] + 1) for c in chunks]
    c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); win = []; cpu_kv = {}
    with torch.no_grad():
        for k in range(nC):
            a, b = S['spans'][k]; cA = fwd(S, a, b, cA, [k]); cache = fwd(S, a, b, cache, [k]); S['VC'].pop(k, None)
            win.append((k, b - a)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                for kk, nn_ in win:
                    if kk not in {x for x, _ in keep}:
                        o0, o1 = pos_in[kk]; cpu_kv[kk] = [(cache.layers[li].keys[:, :, o0:o1].cpu(), cache.layers[li].values[:, :, o0:o1].cpu()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
        mp = maxpos(S, nC - 1); t2 = time.time()
        offA = {}; o = P
        for kk in range(nC): offA[kk] = (o, o + S['spans'][kk][1] - S['spans'][kk][0]); o += S['spans'][kk][1] - S['spans'][kk][0]
        ev_keys = sorted(cpu_kv)
        for x in byv[v]:
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, diag={})
            ev = [kk for kk, (s0, s1) in enumerate(ctimes) if s0 < x['b'] + 1 and s1 > x['a']]; ev_ev = [e for e in ev if e in cpu_kv]
            r['ev_chunks'] = len(ev); r['ev_evicted'] = len(ev_ev)
            r['res']['window only'] = ask(S, cache, None, mp, q); r['res']['full KV'] = ask(S, cA, None, mp, q)
            if ev_ev:
                kv = kv_from(cpu_kv, [{e: torch.arange(cpu_kv[e][0][0].shape[2]) for e in ev_ev} for _ in FULL])
                r['diag']['evidence tokens'] = int(kv[0][0].shape[2]); lens0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; st0 = snapshot(cache)
                try: r['res']['window + all evidence KV (whole-video state)'] = ask(S, cache, kv, mp, q)
                except torch.OutOfMemoryError:
                    r['diag']['evidence OOM'] = True
                    for li in FULL:
                        L_ = cache.layers[li]; extra = L_.keys.shape[2] - lens0[li]
                        if extra > 0: L_.keys = L_.keys[:, :, extra:]; L_.values = L_.values[:, :, extra:]
                    restore(cache, st0); torch.cuda.empty_cache()
                del kv
            if not ev_keys: fo.write(json.dumps(dict(r, kind='q')) + '\n'); continue
            nq_all = len(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False))
            HF = ask_capture(S, cA, mp, q); QF = qvecs(HF, mp, nq_all, last=8)          # full-context queries, last 8 tokens
            HW = ask_capture(S, cache, mp, q); QW = qvecs(HW, mp, nq_all, last=None)    # old bound: window-context queries, all question tokens
            scF, scW = [], torch.zeros(sum(offA[kk][1] - offA[kk][0] for kk in ev_keys), device=DEV)
            for i, li in enumerate(FULL):
                K = cA.layers[li].keys; AF = att_sum(QF[i], K); AW = att_sum(QW[i], K)
                scF.append(torch.cat([AF[offA[kk][0]:offA[kk][1]] for kk in ev_keys])); scW += torch.cat([AW[offA[kk][0]:offA[kk][1]] for kk in ev_keys])
            lens = [offA[kk][1] - offA[kk][0] for kk in ev_keys]; starts = np.cumsum([0] + lens[:-1])
            def to_sel(mask):
                return {kk: mask[s0:s0 + n_].nonzero().squeeze(1).cpu() for kk, s0, n_ in zip(ev_keys, starts, lens)}
            evmask = torch.zeros(sum(lens), dtype=torch.bool, device=DEV)
            for kk, s0, n_ in zip(ev_keys, starts, lens):
                if kk in ev_ev: evmask[s0:s0 + n_] = True
            for B in BS:
                if B >= sum(lens): continue
                selF = []
                for i in range(len(FULL)):
                    m_ = torch.zeros(sum(lens), dtype=torch.bool, device=DEV); m_[scF[i].topk(B).indices] = True; selF.append(m_)
                kv = kv_from(cpu_kv, [to_sel(m_) for m_ in selF]); r['res'][f'window + {B} tokens by full-context question attention, per layer'] = ask(S, cache, kv, mp, q); del kv
                mW = torch.zeros(sum(lens), dtype=torch.bool, device=DEV); mW[scW.topk(B).indices] = True
                kv = kv_from(cpu_kv, [to_sel(mW) for _ in FULL]); r['res'][f'window + {B} tokens by old bound (window-context question, all tokens, shared)'] = ask(S, cache, kv, mp, q); del kv
                if evmask.any():
                    r['diag'][f'evidence share of chosen {B}, full-context'] = round(float(np.mean([float((m_ & evmask).sum()) / B for m_ in selF])), 4)
                    r['diag'][f'evidence share of chosen {B}, old bound'] = round(float((mW & evmask).sum()) / B, 4)
                    r['diag'][f'evidence recall of chosen {B}, full-context'] = round(float(np.mean([float((m_ & evmask).sum()) / float(evmask.sum()) for m_ in selF])), 4)
            fo.write(json.dumps(dict(r, kind='q')) + '\n'); fo.flush()
        fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, sec_stream=round(t2 - t1, 1), sec_q=round(time.time() - t2, 1), mem_GB=round(torch.cuda.max_memory_allocated() / 1e9, 1))) + '\n'); fo.flush()
    print(v, 'chunks', nC, 'q %.0fs mem %.1fGB' % (time.time() - t2, torch.cuda.max_memory_allocated() / 1e9), flush=True)
    del cache, cA, cpu_kv, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
