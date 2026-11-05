"""ovo-58 phase 1: per video, vision tower + merger output for every merged visual token (pooler_output, exactly what fwd() puts in
the embeddings), then fit a ~0.25 GiB hash-grid network offline; save fp16 net + reconstruction stats. Resumable (skips saved nets)."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--qsel', default='data/qsel51.json'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--od', default='results/r58'); ap.add_argument('--videos', default=''); ap.add_argument('--steps', type=int, default=6000)
ap.add_argument('--bs', type=int, default=16384)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
from inr58lib import *
import torch, numpy as np, torch.nn.functional as Fn
OD = os.path.abspath(args.od); NET = f'{OD}/nets'; os.makedirs(NET, exist_ok=True)
SEL = json.load(open(args.qsel)); QS = {int(k): v for k, v in SEL['q'].items()}; VALL = SEL['videos']
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = args.videos.split(',') if args.videos else assign[args.part]
vids = [v for v in vids if not os.path.exists(f'{NET}/{v}.pt')]
print('part', args.part, 'todo', vids, flush=True)
def evchunks(x, nC):
    a, b = float(x['ev_a']), float(x['ev_b']); e0 = int(math.floor(a))
    evk = [k for k in range(e0, max(e0 + 1, int(math.ceil(b)))) if 0 <= k < nC]
    return evk if evk else [min(nC - 1, max(0, e0))]
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = EX.submit(cpu_full, vids[0]) if vids else None
for j, v in enumerate(vids):
    t0 = time.time(); Bc = fut.result(); fut = EX.submit(cpu_full, vids[j + 1]) if j + 1 < len(vids) else None; tcpu = time.time() - t0
    S = build_gpu(Bc); del Bc; nC = len(S['spans']); g = S['grid']
    assert all(tuple(g[k].tolist()) == tuple(g[0].tolist()) for k in range(nC)), 'grids differ'
    hm, wm = int(g[0][1]) // 2, int(g[0][2]) // 2; n = hm * wm
    torch.cuda.synchronize(); t1 = time.time(); X = torch.empty(nC * n, 4096, dtype=torch.bfloat16, device=DEV)
    for i in range(0, nC, 48):
        ks = list(range(i, min(i + 48, nC))); visb(S, ks)
        for k in ks: Xk = S['VC'].pop(k); assert Xk.shape[0] == n, (Xk.shape, n); X[k * n:(k + 1) * n] = Xk
    torch.cuda.synchronize(); tvis = time.time() - t1
    XC = torch.cat([coords(k, hm, wm, DEV) for k in range(nC)])
    torch.manual_seed(0); net = HashINR().to(DEV); mu, V = pca_init(net, X)
    nb = net.nbytes_fp16(); nkeep = nb // (4096 * 2)
    # PCA-256 ceiling (projection cosine) on a sample
    gs = torch.Generator(device=DEV).manual_seed(1); si = torch.randint(len(X), (65536,), device=DEV, generator=gs); Sx = X[si].float()
    pc = Fn.cosine_similarity(mu + ((Sx - mu) @ V) @ V.T, Sx, -1).mean().item()
    t2 = time.time(); hist = fit(net, X, XC, args.steps, bs=args.bs, log=lambda s: print(s, flush=True)); tfit = time.time() - t2
    to_fp16_roundtrip(net); net.eval()
    cs = torch.empty(nC, device=DEV); csm = torch.empty(nC, device=DEV); csu = torch.empty(nC, device=DEV); cc = torch.empty(nC, device=DEV); ccu = torch.empty(nC, device=DEV)
    kept = uniform_kept(nC * n, nkeep).to(DEV)
    t3 = time.time()
    with torch.no_grad():
        for k in range(nC):
            Xk = X[k * n:(k + 1) * n].float(); Yk = decode(net, XC[k * n:(k + 1) * n]).float()
            cs[k] = Fn.cosine_similarity(Yk, Xk, -1).mean(); csm[k] = Fn.cosine_similarity(mu[None].expand_as(Xk), Xk, -1).mean()
            kl = kept[(kept >= k * n) & (kept < (k + 1) * n)] - k * n; assert len(kl) > 0
            Uk = subset_fill(Xk, kl, hm, wm); csu[k] = Fn.cosine_similarity(Uk, Xk, -1).mean()
            cc[k] = Fn.cosine_similarity(Yk - mu, Xk - mu, -1).mean(); ccu[k] = Fn.cosine_similarity(Uk - mu, Xk - mu, -1).mean()
    tdec = time.time() - t3
    evs = sorted({k for i in QS if QALL[i]['video_rel'] == v for k in evchunks(QALL[i], nC)})
    ev = torch.tensor(evs, device=DEV)
    st = dict(video=v, nC=nC, hm=hm, wm=wm, ntok=nC * n, net_bytes=nb, net_gib=nb / 2 ** 30, nkeep_uniform=int(nkeep), steps=args.steps, bs=args.bs,
              cos_all=float(cs.mean()), cos_ev=float(cs[ev].mean()), cos_mean_all=float(csm.mean()), cos_mean_ev=float(csm[ev].mean()),
              cos_uniform_all=float(csu.mean()), cos_uniform_ev=float(csu[ev].mean()), pca256_ceiling=pc, ccos_all=float(cc.mean()), ccos_ev=float(cc[ev].mean()), ccos_uniform_all=float(ccu.mean()), ccos_uniform_ev=float(ccu[ev].mean()), cos_per_sec=[round(float(u), 4) for u in cs],
              hist=hist, sec_cpu_wait=round(tcpu, 1), sec_vision=round(tvis, 1), sec_fit=round(tfit, 1), sec_decode_all=round(tdec, 1),
              decode_tok_per_s=nC * n / tdec, gpu=torch.cuda.get_device_name(0), peak_gb=torch.cuda.max_memory_allocated() / 1e9)
    sd = {k: t.half().cpu() for k, t in net.state_dict().items() if k not in ('res', 'dense', 'dstr', 'off', 'pr')}   # buffers rebuilt by constructor
    torch.save(dict(sd=sd, hm=hm, wm=wm, nC=nC), f'{NET}/{v}.pt.tmp'); os.replace(f'{NET}/{v}.pt.tmp', f'{NET}/{v}.pt')
    json.dump(st, open(f'{NET}/{v}.json', 'w'))
    print(v, 'nC', nC, 'grid', hm, wm, 'bytes', nb, 'cos all %.4f ev %.4f centred %.4f | uniform %.4f/%.4f | mean %.4f | pca256 %.4f' % (st['cos_all'], st['cos_ev'], st['ccos_all'], st['cos_uniform_all'], st['cos_uniform_ev'], st['cos_mean_all'], pc),
          'sec cpu %.0f vis %.0f fit %.0f dec %.0f' % (tcpu, tvis, tfit, tdec), flush=True)
    del X, XC, net, S, cs; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('ALL_DONE', flush=True)
