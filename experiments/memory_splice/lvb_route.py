"""Online merge rules on LVBench (same compressor: QA-only writer; rules differ only in routing). LVBench (76 videos, 1114 MCQ, whole video streamed at 1 fps, 16 s chunks, 4K window, base model): does a general memory help at a fixed total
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


st = torch.load('runs/c6_time/ckpt.pt', map_location='cpu', weights_only=False); writer = Writer4(m=16, K=4, route='time', merge='exact', span=2).to(DEV)
print(writer.load_state_dict(st['writer'], strict=False), flush=True); writer.eval()
RULES = [dict(name='fine-tuned with fixed time (800 samples)', rule='time', ckpt='runs/c8_time8L/ckpt.pt'),
         dict(name='fine-tuned with boundary merging (800 samples)', rule='bound_det', layer=23, delta=0.08, center=True, ckpt='runs/c8_bound8L/ckpt.pt'),
         dict(name='original QA-only writer, fixed time', rule='time'),
         dict(name='original QA-only writer, detected boundaries', rule='bound_det', layer=23, delta=0.08, center=True)]
WRS = {'runs/c6_time/ckpt.pt': writer}
for r_ in RULES:
    ck = r_.get('ckpt')
    if ck and ck not in WRS:
        w_ = Writer4(m=16, K=8, route='time', merge='exact', span=2).to(DEV); print(ck, w_.load_state_dict(torch.load(ck, map_location='cpu', weights_only=False)['writer'], strict=False), flush=True); w_.eval(); WRS[ck] = w_
KS = [8]
def nrm(x): return x / (x.norm() + 1e-8)
class Routed:
    def __init__(s, cfg, K): s.c = cfg; s.items = []; s.mu = None; s.n = 0; s.K = K; s.prevf = None; s.evs = set(); s.visit = {}; s.segof = {}; s.w = WRS[cfg.get('ckpt', 'runs/c6_time/ckpt.pt')]
    def rep(s, it): x = it['fs'] / it['count']; return nrm(x - s.mu if s.c.get('center') else x)
    def new(s, p, z, f, pos, ch): s.items.append(dict(p=p, z=z, tok=s.w.adapt(p), fs=f.clone(), pos=pos, count=1, mem=[ch]))
    def into(s, it, p, z, f, pos, ch):
        it['p'], it['z'] = s.w.combine(it['p'], it['z'], p, z); it['tok'] = s.w.adapt(it['p']); it['fs'] += f; it['pos'] = max(it['pos'], pos); it['count'] += 1; it['mem'].append(ch)
    def pair(s):
        U = s.items; n = len(U); r = s.c['rule']
        if r == 'time':
            cnt = [U[i]['count'] + U[i + 1]['count'] for i in range(n - 1)]; i = int(np.argmin(cnt)); j = i + 1
        else:
            R = torch.stack([s.rep(u) for u in U]); Sm = R @ R.T; Sm.fill_diagonal_(-9)
            if s.c.get('lam'): sz = torch.tensor([float(u['count']) for u in U], device=DEV); Sm = Sm - s.c['lam'] * torch.log(sz[:, None] + sz[None, :])
            if r in ('agg_adj', 'adj_thr'):
                order = np.argsort([min(u['mem']) for u in U]); M = torch.full_like(Sm, -1e9)
                for a, b in zip(order[:-1], order[1:]): M[a, b] = M[b, a] = Sm[a, b]
                Sm = M
            i, j = divmod(int(Sm.argmax()), n); i, j = min(i, j), max(i, j)
        a, b = U[i], U[j]; a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos'])
        a['count'] += b['count']; a['mem'] += b['mem']; U.pop(j)
    def write_oracle(s, p, z, f, pos, ch):
        g = ('ev' if s.c['rule'] == 'oracle_ev' else f'v{s.visit.get(ch, 1)}') if ch in s.evs else 'rest'
        n_or = 1 if s.c['rule'] == 'oracle_ev' else 2
        if g != 'rest':
            it = [u for u in s.items if u.get('g') == g]
            if it: return s.into(it[0], p, z, f, pos, ch)
            s.new(p, z, f, pos, ch); s.items[-1]['g'] = g
            while len(s.items) > s.K and len([u for u in s.items if u.get('g') == 'rest']) >= 2: s.pair_rest()
            return
        rest = [u for u in s.items if u.get('g') == 'rest']
        if rest and rest[-1]['count'] < 2: return s.into(rest[-1], p, z, f, pos, ch)
        if len(rest) >= s.K - n_or: s.pair_rest()
        s.new(p, z, f, pos, ch); s.items[-1]['g'] = 'rest'
    def pair_rest(s):
        R = [u for u in s.items if u.get('g') == 'rest']; cnt = [R[i]['count'] + R[i + 1]['count'] for i in range(len(R) - 1)]; i = int(np.argmin(cnt)); a, b = R[i], R[i + 1]
        a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos']); a['count'] += b['count']; a['mem'] += b['mem']
        s.items = [u for u in s.items if u is not b]
    def write(s, H, pos, ch):
        p, z = s.w.compress_acc(H); f = H[s.c.get('layer', 7)].float().mean(0); s.n += 1; s.mu = f.clone() if s.mu is None else s.mu + (f - s.mu) / s.n; U = s.items; r = s.c['rule']
        if r == 'bound_det':
            prev = s.prevf; s.prevf = f
            if U and prev is not None and 1 - float(nrm(prev) @ nrm(f)) <= s.c['delta']: return s.into(U[-1], p, z, f, pos, ch)
            if U and len(U) >= s.K:
                if s.c.get('pairsel') == 'count':
                    cnt = [U[i]['count'] + U[i + 1]['count'] for i in range(len(U) - 1)]; i = int(np.argmin(cnt))
                else:
                    R = torch.stack([s.rep(u) for u in U]); i = int(np.argmax([float(R[i] @ R[i + 1]) for i in range(len(U) - 1)]))
                a, b = U[i], U[i + 1]
                a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos']); a['count'] += b['count']; a['mem'] += b['mem']
                s.items = [u for u in U if u is not b]
            return s.new(p, z, f, pos, ch)
        if r == 'oracle_bound':
            if U and s.segof.get(ch) == s.segof.get(U[-1]['mem'][-1]): return s.into(U[-1], p, z, f, pos, ch)
            if U and len(U) >= s.K:
                cnt = [U[i]['count'] + U[i + 1]['count'] for i in range(len(U) - 1)]; i = int(np.argmin(cnt)); a, b = U[i], U[i + 1]
                a['p'], a['z'] = s.w.combine(a['p'], a['z'], b['p'], b['z']); a['tok'] = s.w.adapt(a['p']); a['fs'] += b['fs']; a['pos'] = max(a['pos'], b['pos']); a['count'] += b['count']; a['mem'] += b['mem']
                s.items = [u for u in U if u is not b]
            return s.new(p, z, f, pos, ch)
        if r.startswith('oracle'): return s.write_oracle(p, z, f, pos, ch)
        if not U: return s.new(p, z, f, pos, ch)
        if r == 'time' and U[-1]['count'] < 2: return s.into(U[-1], p, z, f, pos, ch)
        if r == 'adj_thr':
            fc = nrm(f - s.mu if s.c.get('center') else f)
            if float(s.rep(U[-1]) @ fc) > s.c['tau']: return s.into(U[-1], p, z, f, pos, ch)
        if r == 'thr':
            fc = nrm(f - s.mu if s.c.get('center') else f); sims = torch.stack([s.rep(u) @ fc for u in U]); j = int(sims.argmax())
            if float(sims[j]) > s.c['tau']: return s.into(U[j], p, z, f, pos, ch)
        if len(U) >= s.K: s.pair()
        s.new(p, z, f, pos, ch)
    def kv(s, gain=1.0):
        if not s.items: return None
        return [((k.float() * gain).to(k.dtype), v) for k, v in s.w.kv(dict(items=s.items))]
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
    caps = sorted({B} | {B - 16 * k for k in KS}); stores = {cp: RawStore(cp, 'chunk') for cp in caps}; RT = {(r['name'], k): Routed(r, k) for r in RULES for k in KS}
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
                    Hk = Hs.pop(kk)
                    for rt in RT.values(): rt.write(Hk, maxpos(S, kk), kk)
                    for stt in stores.values(): stt.add(Kr, Vr, sv, kk, kk)
        mp = maxpos(S, nC - 1); M1 = {key: rt.kv(1.0) for key, rt in RT.items()}; M5 = {key: rt.kv(0.5) for key, rt in RT.items()}
        for x in byv[v]:
            q = x['question']; r = res[x['uid']]
            r['window only'] = ask(S, cache, None, mp, q)
            for cp, stt in stores.items(): r[f'raw {cp}'] = ask(S, cache, stt.kv(), mp, q)
            for (nm, k), rt in RT.items():
                cp = B - 16 * k; r[f'{nm}, {k} units: memory'] = ask(S, cache, M1[(nm, k)], mp, q)
                r[f'{nm}, {k} units: memory (key gain 0.5) + raw {cp}'] = ask(S, cache, catkv([M5[(nm, k)], stores[cp].kv()]), mp, q)
            ev = {c_ for c_ in range(nC) if c_ * CH < float(x['b']) and (c_ + 1) * CH > float(x['a'])}; x['_ev'] = sorted(ev)
            for (nm, k), rt in RT.items():
                ein = [c_ for c_ in ev if any(c_ in it['mem'] for it in rt.items)]
                if ein:
                    cnt = [sum(1 for c_ in it['mem'] if c_ in ev) for it in rt.items]; j = int(np.argmax(cnt))
                    r.setdefault('_route', {})[f'{nm}, {k} units'] = dict(cov=cnt[j] / len(ein), pur=cnt[j] / rt.items[j]['count'], sizes=sorted([it['count'] for it in rt.items], reverse=True)[:4])
    for x in byv[v]: fo.write(json.dumps(dict(uid=x['uid'], video=v, answer=x['answer'], qtype=x['qtype'], res={kk: vv for kk, vv in res[x['uid']].items() if not kk.startswith('_')}, route=res[x['uid']].get('_route', {}), kind='q')) + '\n')
    fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, sec=round(time.time() - t0, 1))) + '\n'); fo.flush(); print(v, nC, round(time.time() - t0, 1), flush=True)
    del S, cache, stores, RT, M1, M5; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
