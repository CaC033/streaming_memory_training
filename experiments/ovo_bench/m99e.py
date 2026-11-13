"""ovo-99 stage 2 held-out evaluation on long_train (results/r99/data.json held-out streams). One carved B1 stream per stream (detail budget
--bud), segment sections written by side forward from the current stream state at each 30-s tile end (as training): N = trained projector
own stream tiles, NX = trained projector, the next held-out stream's tiles (cycled to the same count, same slots), I = initial projector
(ovo-97) own. Merged group = mean of its tiles' KV (smallest-summed-count adjacent merge, cap 512). Reads (question at the stream end,
detail store + section + recent window): none, N, NX, I. Letters + hidden distance / KL to the full-KV teacher (results/r99/cache)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--ckpt', default='results/r99/train/final.pt'); ap.add_argument('--init', default='results/r97/ckpt/kvonly_distill.pt')
ap.add_argument('--bud', type=int, default=8192); ap.add_argument('--outdir', default='results/r99/heldeval'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
import memc as _mc
VSTART, VEND = _mc.VSTART, _mc.VEND; CAPSEG, GWS = 512, 10; GMAX = CAPSEG // GWS
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); CD = f'{B}/results/r99/cache'; TD = f'{B}/results/r99/tiles'
DATA = json.load(open(f'{B}/results/r99/data.json')); HE = [o for o in DATA if o['split'] == 'heldout']
todo = HE[:1] if args.smoke else HE[args.part::args.nparts]; todo = [o for o in todo if not os.path.exists(f"{OD}/{o['stream']}.json")]
PJ = {'N': load_proj(f'{B}/{args.ckpt}', 8), 'I': load_proj(f'{B}/{args.init}', 8)}
for p_ in PJ.values(): p_.eval()
EV = EMB(torch.tensor([VSTART, VEND], device=DEV))
def groups_for(nT):
    G = []
    for t in range(nT):
        G.append([t])
        while len(G) > GMAX:
            cs = [len(G[i]) + len(G[i + 1]) for i in range(len(G) - 1)]; g_ = int(np.argmin(cs)); G[g_] = G[g_] + G[g_ + 1]; del G[g_ + 1]
    return G
def section_from(RAW, G):
    E = {}
    for li in FULL:
        K = torch.cat([torch.stack([RAW[t][li][0] for t in mem]).float().mean(0) for mem in G], 2).to(torch.bfloat16)
        V = torch.cat([torch.stack([RAW[t][li][1] for t in mem]).float().mean(0) for mem in G], 2).to(torch.bfloat16); E[li] = (K, V)
    return E, {li: torch.zeros(E[li][0].shape[2], device=DEV) for li in FULL}
def one(o, pairs):
    t0 = time.time(); tim = {}; Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1)
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    z = np.load(f"{TD}/{o['stream']}.npz"); kends = [int(k) for k in z['kend']]; nT = len(kends)
    u = HE[(HE.index(o) + 1) % len(HE)]; zu = np.load(f"{TD}/{u['stream']}.npz"); Wx = zu['tile'].astype(np.float32)[np.arange(nT) % len(zu['tile'])]
    Wo = z['tile'].astype(np.float32); T = torch.load(f"{CD}/{o['stream']}_teach.pt")
    with torch.no_grad():
        SOFT = {'N': PJ['N'](torch.from_numpy(Wo).to(DEV)), 'NX': PJ['N'](torch.from_numpy(Wx).to(DEV)), 'I': PJ['I'](torch.from_numpy(Wo).to(DEV))}
    RAW = {k: [None] * nT for k in SOFT}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for src in SOFT:
                lm(inputs_embeds=torch.cat([EV[:1], SOFT[src][t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
                RAW[src][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    nsched = [min(args.bud, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    SM = {}
    if args.smoke:
        cR, _, _ = stream90(S, int(o['stream']), VCc, nsched, nsec); KR = {li: (cR.layers[li].keys.clone(), cR.layers[li].values.clone()) for li in FULL}; LR = lin_states(cR); del cR; torch.cuda.empty_cache()
    t1 = time.time(); cache, lay, st = stream90(S, int(o['stream']), VCc, nsched, nsec, hook=hook); tim['stream'] = round(time.time() - t1, 1)
    if args.smoke:
        SM['stream_kv_bitwise_with_vs_without_side'] = all(torch.equal(cache.layers[li].keys, KR[li][0]) and torch.equal(cache.layers[li].values, KR[li][1]) for li in FULL)
        L2_ = lin_states(cache); SM['deltanet_bitwise'] = all(torch.equal(L2_[i][0], LR[i][0]) and torch.equal(L2_[i][1], LR[i][1]) for i in LR); del KR, LR
    del VCc; torch.cuda.empty_cache(); G = groups_for(nT); SEC = {k: section_from(RAW[k], G) for k in SOFT}
    R_ = {k: dict(lg=[], hd=[], kl=[]) for k in ['none'] + list(SOFT)}
    with torch.no_grad():
        for q, tq in zip(o['questions'], T):
            sid = tq['sid'].to(DEV); Ht = tq['H'].to(DEV); lt = tq['lg'].to(DEV)
            for k in R_:
                lg, H = qpass(cache, mp, sid) if k == 'none' else qpass(cache, mp, sid, *SEC[k])
                R_[k]['lg'].append([round(float(x), 4) for x in lg]); R_[k]['hd'].append(round(float(hid_dist(H, Ht)), 5)); R_[k]['kl'].append(round(float(kl5(lg, lt)), 5))
    info = dict(stream=o['stream'], other=u['stream'], nC=nC, nT=nT, G=len(G), sec=tim, total=round(time.time() - t0, 1), gt=[q['gt'] for q in o['questions']],
                role=[q['role'] for q in o['questions']], type=[q['type'] for q in o['questions']], teacher=[[round(float(x), 4) for x in t['lg']] for t in T],
                res=R_, budget=st, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0))
    json.dump(info, open(f"{OD}/{o['stream']}.json.tmp", 'w')); os.replace(f"{OD}/{o['stream']}.json.tmp", f"{OD}/{o['stream']}.json")
    print(o['stream'], 'sec', tim, 'right', {k: sum(int(np.argmax(x)) == g for x, g in zip(v['lg'], info['gt'])) for k, v in R_.items()}, 'hd', {k: round(float(np.mean(v['hd'])), 4) for k, v in R_.items()}, 'smoke', SM, 'budget', st, flush=True)
    del S, cache, RAW, SEC; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode_stream, todo[0])} if todo else {}
for j, o in enumerate(todo):
    pairs = fut.pop(j).result()
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode_stream, todo[j + 1])
    one(o, pairs); del pairs
print('ALL_DONE', flush=True)
