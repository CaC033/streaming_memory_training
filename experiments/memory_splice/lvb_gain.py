"""Answer-time reading of the general memory: key gain sweep and token positions (segment end / middle / spread over the segment). LVBench (76 videos, 1114 MCQ, whole video streamed at 1 fps, 16 s chunks, 4K window, base model): does a general memory help at a fixed total
budget of 4096 stored tokens, where most details are necessarily lost? One stream per video (memory is NOT shown to later chunks, so the stream and
the raw-only baseline are those of the unchanged model); several writers are updated in parallel on the same evicted chunks.
Raw details: per-chunk equal quota of the top-10% later-use candidates (bounded). Conditions per question: window only, raw 4096, and for each
writer config: memory alone, memory + raw (4096 - memory tokens)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--out'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=10); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]; os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
from decord import VideoReader, cpu
E = '/data/gpfs/projects/punim2888/InteractionMEM-TTT/experiments/lvu_oracle_ecbench/data'; W = 4096; B = 4096; CH = 16


CFG = [('QA-only', 'runs/c6_time/ckpt.pt'), ('reconstruction', 'runs/rec16/ckpt.pt')]; m, K = 16, 4; CAPR = B - m * K
WR = {}
for name, ck in CFG:
    st = torch.load(ck, map_location='cpu', weights_only=False); w = Writer4(m=m, K=K, route='time', merge='exact', span=2).to(DEV)
    print(name, w.load_state_dict(st['writer'], strict=False), flush=True); w.eval(); WR[name] = w
def kv_custom(w, bank, spans, gain=1.0, posmode='end'):
    out = []
    for i, li in enumerate(FULL):
        T = torch.cat([it['tok'][i] for it in bank['items']], 0).to(torch.bfloat16); attn = lm.layers[li].self_attn; N = T.shape[0]
        k = attn.k_norm(attn.k_proj(T).view(N, -1, attn.head_dim)).transpose(0, 1)[None]
        v = (attn.v_proj(T).view(N, -1, attn.head_dim).transpose(0, 1)[None] * w.vgate[i]).to(torch.bfloat16); ps = []
        for it in bank['items']:
            lo, hi = spans[it['uid']]; n_ = it['tok'].shape[1]
            if posmode == 'end': ps += [it['pos']] * n_
            elif posmode == 'middle': ps += [(lo + hi) // 2] * n_
            else: ps += np.linspace(lo, hi, n_).round().astype(int).tolist()
        pos = torch.tensor(ps, device=DEV).view(1, 1, -1).expand(3, 1, -1)
        cos, sin = lm.rotary_emb(T[None], pos); _, k = apply_rotary_pos_emb(k, k, cos, sin)
        out.append(((k * w.kgate[i] * gain).to(torch.bfloat16), v))
    return out
Q = [json.loads(l) for l in open(f'{E}/lvb_mcq76.jsonl')]; byv = {}
for x in Q: byv.setdefault(x['video'], []).append(x)
dur = json.load(open(f'{E}/lvb76_durations.json')); vids = sorted(byv, key=lambda v: -float(dur.get(v, 0)))
vids = [v for i, v in enumerate(vids) if i % args.nparts == args.part]
if args.limit: vids = vids[:args.limit]
done = set(json.loads(l)['video'] for l in open(args.out) if json.loads(l).get('kind') == 'video') if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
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
    try: lg, _ = answer(S, cache, mp, q)
    finally:
        for li in FULL:
            L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
        restore(cache, st)
    return lg[:4].float().log_softmax(0).cpu().numpy().round(4).tolist()
for v in vids:
    if v in done: continue
    t0 = time.time(); S, T = build_video(v); nC = len(S['spans']); P = S['P']; res = {x['uid']: {} for x in byv[v]}; seed_of(v)
    rawB = RawStore(B, 'chunk'); rawC = RawStore(CAPR, 'chunk'); banks = {nm: dict(items=[]) for nm in WR}; spans = {nm: {} for nm in WR}
    with torch.no_grad():
        cache = fwd(S, 0, P, None); win = []; use = {}; Hs = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; H = CAP['H']; Hs[k] = H; S['VC'].pop(k, None)
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv in pend:
                    Hk = Hs.pop(kk); lo = int(S['pos'][:, :, S['spans'][kk][0]].min()); hi = maxpos(S, kk)
                    for nm, w in WR.items():
                        uid = w.write(banks[nm], Hk, hi, k)
                        for a, b in banks[nm].pop('relabel', []):
                            spans[nm][b] = (min(spans[nm][a][0], spans[nm][b][0]), max(spans[nm][a][1], spans[nm][b][1])); spans[nm].pop(a)
                        o = spans[nm].get(uid, (lo, hi)); spans[nm][uid] = (min(o[0], lo), max(o[1], hi))
                    rawB.add(Kr, Vr, sv, kk, kk); rawC.add(Kr, Vr, sv, kk, kk)
        mp = maxpos(S, nC - 1)
        mems = {(nm, g, pm): kv_custom(WR[nm], banks[nm], spans[nm], g, pm) for nm in WR for g, pm in [(0.5, 'end'), (0.75, 'end'), (1.0, 'end'), (1.25, 'end'), (1.0, 'middle'), (1.0, 'spread')]}
        for x in byv[v]:
            q = x['question']; r = res[x['uid']]
            r[f'raw {B}'] = ask(S, cache, rawB.kv(), mp, q); r[f'raw {CAPR}'] = ask(S, cache, rawC.kv(), mp, q)
            for (nm, g, pm), mem in mems.items(): r[f'{nm} memory (key gain x{g}, positions at segment {pm}) + raw {CAPR}'] = ask(S, cache, catkv([mem, rawC.kv()]), mp, q)
    for x in byv[v]: fo.write(json.dumps(dict(uid=x['uid'], video=v, answer=x['answer'], qtype=x['qtype'], res=res[x['uid']], kind='q')) + '\n')
    fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, sec=round(time.time() - t0, 1))) + '\n'); fo.flush(); print(v, nC, round(time.time() - t0, 1), flush=True)
    del S, cache, rawB, rawC, mems, banks; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
