"""Complementary vs overlapping fusion of general memory and raw details. LVBench (76 videos, 1114 MCQ, whole video streamed at 1 fps, 16 s chunks, 4K window, base model): does a general memory help at a fixed total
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
    st = torch.load(ck, map_location='cpu', weights_only=False)
    for mode in ['overlapping', 'complementary']:
        w = Writer4(m=m, K=K, route='time', merge='exact', span=2).to(DEV); print(name, mode, w.load_state_dict(st['writer'], strict=False), flush=True); w.eval(); WR[(name, mode)] = w
class RawStoreH(RawStore):
    """Raw store that also keeps the captured hidden states of its tokens, so tokens it drops can be folded into their segment's general memory."""
    def add(self, K, V, s, lab, chunk=-1, Hrows=None):
        self.dropped = []
        if self.K is None: self.H = Hrows
        else: self.H = {li: torch.cat([self.H[li], Hrows[li]]) for li in FULL}
        RawStore.add(self, K, V, s, lab, chunk); return self.dropped
    def prune(self):
        N = len(self.s)
        if N <= self.cap: return
        old_ch = self.ch.clone(); old_H = self.H; old = (self.K, self.V, self.s, self.u)
        tag = torch.arange(N, device=DEV); self.s_tag = tag
        # reuse parent pruning on an index-carrying copy
        Kk, Vv = self.K, self.V; self.K = [tag.view(1, 1, -1, 1).float()]; self.V = [tag.view(1, 1, -1, 1).float()]
        RawStore.prune(self); kept = self.K[0].view(-1).long()
        self.K = [k[:, :, kept] for k in Kk]; self.V = [v[:, :, kept] for v in Vv]
        drop = torch.ones(N, dtype=torch.bool, device=DEV); drop[kept] = False; di = drop.nonzero().squeeze(1)
        self.dropped = [(int(c), {li: old_H[li][di[old_ch[di] == c]] for li in FULL}) for c in old_ch[di].unique().tolist()]
        self.H = {li: old_H[li][kept] for li in FULL}
def fold(w, bank, c2u, dropped):
    """Exact online-softmax merge of tokens dropped by the raw store into the unit that holds their chunk."""
    by = {}
    for c, Hr in dropped:
        u = c2u[c]; by.setdefault(u, []).append(Hr)
    for u, L in by.items():
        it = [x for x in bank['items'] if x['uid'] == u][0]; Hc = {li: torch.cat([h[li] for h in L]) for li in FULL}
        p2, z2 = w.compress_acc(Hc); it['p'], it['z'] = w.combine(it['p'], it['z'], p2, z2); it['tok'] = w.adapt(it['p'])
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
    rawB = RawStore(B, 'chunk'); rawC = RawStoreH(CAPR, 'chunk'); banks = {nm: dict(items=[]) for nm in WR}; c2u = {nm: {} for nm in WR}
    nfold = 0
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
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values, tp.indices))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv, ii in pend:
                    Hk = Hs.pop(kk); L_ = Hk[FULL[0]].shape[0]; msk = torch.ones(L_, dtype=torch.bool, device=DEV); msk[ii] = False
                    Hc = {li: Hk[li][msk] for li in FULL}; Hcand = {li: Hk[li][ii] for li in FULL}
                    for nm, w in WR.items():
                        uid = w.write(banks[nm], Hk if nm[1] == 'overlapping' else Hc, maxpos(S, kk), k); c2u[nm][kk] = uid
                        for a, b in banks[nm].pop('relabel', []):
                            for c in c2u[nm]:
                                if c2u[nm][c] == a: c2u[nm][c] = b
                    rawB.add(Kr, Vr, sv, kk, kk); dropped = rawC.add(Kr, Vr, sv, kk, kk, Hrows=Hcand); nfold += sum(len(h[FULL[0]]) for _, h in dropped)
                    for nm, w in WR.items():
                        if nm[1] == 'complementary' and dropped: fold(w, banks[nm], c2u[nm], dropped)
        mp = maxpos(S, nC - 1); mems = {nm: WR[nm].kv(banks[nm]) for nm in WR}
        for x in byv[v]:
            q = x['question']; r = res[x['uid']]
            r[f'raw {B}'] = ask(S, cache, rawB.kv(), mp, q); r[f'raw {CAPR}'] = ask(S, cache, rawC.kv(), mp, q)
            for nm in WR: r[f'{nm[0]}, {nm[1]} memory + raw {CAPR}'] = ask(S, cache, catkv([mems[nm], rawC.kv()]), mp, q)
    for x in byv[v]: fo.write(json.dumps(dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res=res[x['uid']], kind='q')) + '\n')
    fo.write(json.dumps(dict(video=v, kind='video', chunks=nC, folded=nfold, sec=round(time.time() - t0, 1))) + '\n'); fo.flush(); print(v, nC, nfold, round(time.time() - t0, 1), flush=True)
    del S, cache, rawB, rawC, mems, banks; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
