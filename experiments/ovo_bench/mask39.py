"""ovo-39 (2026-11-01): which other moments outweigh the evidence? Full KV (ovo-38 encoding), difficulty-1 questions of ovo-38 (full KV wrong,
clip right) and the ovo-38 both-right controls. Remove k one-second chunks from the full-attention KV only (DeltaNet state untouched):
  top      the k non-evidence chunks with the most question attention (layers 15/19/23, all heads, mean over answer-suffix tokens),
           chunks within 4 s of the evidence excluded
  random   k random non-evidence chunks from the same candidate pool (2 draws)
  adjacent the k chunks nearest to the evidence span (outside it)
k in K. Readouts per condition: option logits, logit lens (layer-23 evidence push vs question only), evidence attention mass per layer/head."""
import os, sys, json, time, math, argparse, glob
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--out', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--block', type=int, default=48)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m39lib import *
import torch, numpy as np
assert FPS == 2 and CS == 1
K = [8, 32, 128, 512]; GUARD = 4; RANKL = [FULL.index(l) for l in (15, 19, 23)]
OUT = os.path.abspath(args.out); OD = os.path.dirname(OUT); NPZ = f'{OD}/npz'; os.makedirs(NPZ, exist_ok=True)
BAD = {1599, 3479, 3485, 2810}
R38 = {}
for f in sorted(glob.glob(f'{B}/results/r38/full_p*.jsonl')):
    for l in open(f):
        r = json.loads(l); R38.setdefault(r['id'], r)
SELQ = {i: r for i, r in R38.items() if r.get('role') in ('inrun_D1', 'control') and i not in BAD}
need = {}
for r in SELQ.values(): need[r['video']] = r['nC']
order = sorted(need, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v] ** 2
vids = assign[args.part] if not args.smoke else [sorted(need, key=lambda v: need[v])[0]]
DONE = set()
if os.path.exists(OUT):
    for l in open(OUT):
        try: DONE.add(json.loads(l)['id'])
        except Exception: pass
fo = open(OUT, 'a')
def R4(t): return [[round(float(u), 4) for u in r] for r in t] if t.dim() == 2 else [round(float(u), 4) for u in t]
pre_q, post_q = qprefix(); cq, mpq = prefill_q(pre_q)
def cpu_full(v):
    V = Vid(v, all_frames=True); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return V, Bc
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); vids = [v for v in vids if any(r['video'] == v and i not in DONE for i, r in SELQ.items())]
fut = {vids[0]: EX.submit(cpu_full, vids[0])} if vids else {}
print('videos', len(vids), 'questions', sum(1 for r in SELQ.values() if r['video'] in vids), flush=True)
for vi, v in enumerate(vids):
    t0 = time.time(); V, Bc = fut.pop(v).result()
    if vi + 1 < len(vids): fut[vids[vi + 1]] = EX.submit(cpu_full, vids[vi + 1])
    S = build_gpu(Bc); S['ks'] = Bc['ks']; del Bc; assert S['post'] == post_q; nC = V.nC
    cache, mp = prefill(S, args.block); kidF = kid_of(S); tpre = time.time() - t0
    qs = sorted(i for i, r in SELQ.items() if r['video'] == v and i not in DONE)
    if args.smoke: qs = qs[:args.smoke]
    for i in qs:
        t1 = time.time(); x = QALL[i]; r38 = SELQ[i]; assert r38['nC'] == nC; sid = suffix(x, S['post']); e0, e1 = r38['evk']
        att = dict(kid=kidF, nseg=nC + 1)
        rF = apass(cache, mp, sid, lens=True, att=att); rQ = apass(cq, mpq, sid, lens=True)
        rank = rF['att']['mean'][RANKL, :, :nC].mean((0, 1)).numpy()                                  # per-chunk question attention
        ch = np.arange(nC); evm = (ch >= e0) & (ch <= e1); cand = ch[(ch < e0 - GUARD) | (ch > e1 + GUARD)]
        dist = np.where(ch < e0, e0 - ch, ch - e1); adj_order = ch[~evm][np.argsort(dist[~evm], kind='stable')]
        top_order = cand[np.argsort(-rank[cand], kind='stable')]
        conds = []
        for k in K:
            if k > len(cand): continue
            conds.append((f'top {k}', top_order[:k]))
            for d in range(2): conds.append((f'random {k} #{d}', np.random.default_rng(i * 1000 + k * 10 + d).choice(cand, k, replace=False)))
            conds.append((f'adjacent {k}', adj_order[:k]))
        row = dict(id=i, video=v, role=r38['role'], grp=r38['grp'], task=r38['task'], gt=x['gt'], nC=nC, evk=[e0, e1], ncand=int(len(cand)),
                   lgF=R4(rF['lg']), lensF=R4(rF['lens']), lgQ=R4(rQ['lg']), lensQ=R4(rQ['lens']), lgF38=r38['lgF'], lgC38=r38['lgC'], conds={})
        tot = rank.sum(); evi = torch.as_tensor(evm.nonzero()[0]); evh = {'base': (rF['att']['mean'][:, :, evi].sum(-1).numpy(), rF['att']['last'][:, :, evi].sum(-1).numpy())}
        for name, rem in conds:
            keep = torch.ones(len(kidF), dtype=torch.bool, device=DEV); rm = torch.zeros(nC + 1, dtype=torch.bool, device=DEV); rm[torch.as_tensor(rem, device=DEV)] = True
            keep &= ~rm[kidF]; ki = keep.nonzero().squeeze(1)
            kv = {li: (cache.layers[li].keys[:, :, ki], cache.layers[li].values[:, :, ki]) for li in FULL}
            r = apass(cache, mp, sid, lens=True, att=dict(kid=kidF[ki], nseg=nC + 1), kv=kv); del kv
            row['conds'][name] = dict(lg=R4(r['lg']), lens23=R4(r['lens'][23]), lens=R4(r['lens']), removed_rank_mass=round(float(rank[rem].sum() / tot), 4),
                                      ntok_removed=int((~keep).sum()))
            evh[name] = (r['att']['mean'][:, :, evi].sum(-1).numpy(), r['att']['last'][:, :, evi].sum(-1).numpy())
        np.savez_compressed(f'{NPZ}/{i}_mask.npz', rank=rank.astype(np.float32), names=np.array(list(evh)),
                            ev_mean=np.stack([evh[n][0] for n in evh]).astype(np.float32), ev_last=np.stack([evh[n][1] for n in evh]).astype(np.float32))
        row['sec_q'] = round(time.time() - t1, 1); fo.write(json.dumps(row) + '\n'); fo.flush()
    print(vi + 1, '/', len(vids), v, 'chunks', nC, 'prefill s', round(tpre, 1), 'total s', round(time.time() - t0, 1), 'GB', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    del cache, S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
