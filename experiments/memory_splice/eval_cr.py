"""Option C checkpoints (trained memory items, routing cosine / fifo / single / v1) with and without a raw 5% detail store (later-use selection
per evicted chunk). Same streaming as memc.stream (memory visible to later chunks), 4K window; asks at 120/240/480 s after evidence end."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples'); ap.add_argument('--out'); ap.add_argument('--ckpt'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=5)
ap.add_argument('--dists', default='120,240,480'); args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc3 import *
st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
writer = (Writer(m=a.get('m', 16), K=a.get('K', 16)) if a.get('route', 'v1') == 'v1' else Writer2(m=a.get('m', 16), K=a.get('K', 16), route=a['route'])).to(DEV)
print('load', writer.load_state_dict(st['writer']), 'route', a.get('route'), 'K', a.get('K'), flush=True); writer.eval()
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]
PS = [int(x) for x in args.parts.replace(':', ',').split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a')
def att(qv, K):
    rep = qv.shape[1] // K.shape[1]
    return torch.softmax(qv.float() @ K.repeat_interleave(rep, 1).float().transpose(-1, -2) / math.sqrt(qv.shape[-1]), -1)[0]
def catkv(parts):
    parts = [p for p in parts if p is not None]
    if not parts: return None
    return [(torch.cat([p[i][0] for p in parts], 2), torch.cat([p[i][1] for p in parts], 2)) for i in range(len(FULL))]
def L(S, cache, mem, mp, q):
    c1 = copy.deepcopy(cache)
    if mem is not None: set_mem(c1, mem)
    return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; P = S['P']
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=S['ev_chunks'], res={}); stats = []
    with torch.no_grad():
        c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}; RAW = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k])
            n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); H = CAP['H']; Hs[k] = H
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); m = max(1, round(0.05 * (o1 - o0)))
                    idx = u.topk(m).indices.sort().values + o0; RAW[kk] = [(cache.layers[li].keys[:, :, idx].clone(), cache.layers[li].values[:, :, idx].clone()) for li in FULL]
                apply_keep(cache, win, keep, P); win = keep
                for kk in gone: writer.write(bank, Hs.pop(kk), maxpos(S, kk), k, stats)
                mem = writer.kv(bank)
            for d in asks.get(k, []):
                mp = maxpos(S, k); r = rec['res'].setdefault(str(d), {})
                r['evidence fully evicted'] = int(all(e in RAW for e in S['ev_chunks']))
                raw5 = catkv([RAW[e] for e in sorted(RAW)]); dm = detach_mem(mem)
                r['full KV'] = L(S, cA, None, mp, q); r['window only'] = L(S, cache, None, mp, q); r['trained memory'] = L(S, cache, dm, mp, q)
                r['raw 5%'] = L(S, cache, raw5, mp, q); r['trained memory + raw 5%'] = L(S, cache, catkv([dm, raw5]), mp, q)
                r['n'] = dict(memory=0 if dm is None else int(dm[0][0].shape[2]), raw5=0 if raw5 is None else int(raw5[0][0].shape[2]), items=len(bank['items']))
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, cA, RAW, S; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
