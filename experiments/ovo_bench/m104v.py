"""ovo-104 early signal (validation videos, no grad). Per validation stream: the same B1-like stream with segment writes as training, written
twice at the same slots: own = projector on this stream's WeMM-2B segment vectors; other = projector on the next validation stream's vectors
(cycled to the same count; different videos). Masked read at the stream end (prefix + recent window, DeltaNet stream-end state) for every
segment group with a usable target: cross-entropy of the group's own description with the own group, with the other stream's group in the
same slot, and with no segment. --ckpt projector; one json per stream."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--ckpt', default='results/r104/warm/final.pt'); ap.add_argument('--outdir', default='results/r104/val_warm'); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
VA = [o for o in load_streams('val') if os.path.exists(f"{TD4}/{o['stream']}.npz")]
todo = VA[:1] if args.smoke else VA[args.part::args.nparts]; todo = [o for o in todo if not os.path.exists(f"{OD}/{o['stream']}.json")]
proj = Proj100(json.load(open(f'{B}/results/r104/warm_smoke/vis_rms.json'))['vis_rms']).to(DEV) if args.ckpt == 'scratch' else load_proj100(f'{B}/{args.ckpt}'); proj.eval()
def one(o, pairs):
    t0 = time.time(); Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp = maxpos(S, nC - 1); VCc = vision_all(S)
    z = np.load(f"{TD4}/{o['stream']}.npz"); kends = [int(k) for k in z['kend']]; nT = len(kends)
    u = VA[(VA.index(o) + 1) % len(VA)]; zu = np.load(f"{TD4}/{u['stream']}.npz")
    with torch.no_grad():
        SOFT = {'own': proj(torch.from_numpy(z['tile'].astype(np.float32)).to(DEV)), 'other': proj(torch.from_numpy(zu['tile'].astype(np.float32)[np.arange(nT) % len(zu['tile'])]).to(DEV))}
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
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    with torch.no_grad():
        cache, lay, st = stream100(S, int(o['stream'][1:]), VCc, nsched, nsec, hook=hook); del VCc
        G = groups_for(nT); KV = {src: ({li: torch.cat([RAW[src][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[src][t][li][1] for t in range(nT)]) for li in FULL}) for src in SOFT}
        set_kv(cache, masked_kv(cache, lay)); res = []
        for g, mem in enumerate(G):
            tg = target_ids(o, mem)
            if len(tg) <= 8: continue
            r = dict(g=g, mem=mem, ntok=len(tg))
            for src in SOFT: r[src] = round(float(desc_ce(cache, mp, tg, *sec_mean(KV[src][0], KV[src][1], [mem]))), 5)
            r['none'] = round(float(desc_ce(cache, mp, tg)), 5); res.append(r)
    info = dict(stream=o['stream'], other=u['stream'], nC=nC, nT=nT, G=len(G), res=res, budget=st['over_base_max'], total=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0))
    json.dump(info, open(f"{OD}/{o['stream']}.json.tmp", 'w')); os.replace(f"{OD}/{o['stream']}.json.tmp", f"{OD}/{o['stream']}.json")
    a = np.array([[r['own'], r['other'], r['none']] for r in res]); print(o['stream'], 'groups', len(res), 'ce own/other/none', a.mean(0).round(4), 'own<other', int((a[:, 0] < a[:, 1]).sum()), 'sec', info['total'], flush=True)
    del S, cache, RAW, KV; torch.cuda.empty_cache()
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode_vript, todo[0])} if todo else {}
for j, o in enumerate(todo):
    pairs = fut.pop(j).result()
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode_vript, todo[j + 1])
    one(o, pairs); del pairs
print('ALL_DONE', flush=True)
