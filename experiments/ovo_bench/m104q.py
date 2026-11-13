"""ovo-104 equivalence check (smoke, no training run): one Vript training stream, the same 5 target groups, warm-up final projector.
Path A = the current per-step path (m104t.step_one without monitoring reads): stream with no-grad writes, reads with grad on the detached
segment KV, writes recomputed with grad from per-segment snapshots, segment-KV grads pushed into the projector.
Path B = one-pass path (m104one): stream once with full snapshots of every segment end; writes from the snapshots with grad; reads; one backward.
Compare loss and projector gradients; then apply ONE identical AdamW update and compare again: path A reruns the stream, path B reuses
the snapshots taken before the update."""
import os, sys, json, time, random, copy
sys.argv = [sys.argv[0]]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104one import *
o = [x for x in load_streams('train') if os.path.exists(f"{TD4}/{x['stream']}.npz")][1]; seed = int(o['stream'][1:])
proj = load_proj100(f'{B}/results/r104/warm/final.pt'); proj.train(); torch.manual_seed(0)
for m_ in proj.modules():
    if isinstance(m_, nn.Dropout): m_.p = 0.0   # no dropout so both paths see the same projector function
G = groups_for(len(o['tiles'])); ok = [g for g in range(len(G)) if len(target_ids(o, G[g])) > 8]; groups = sorted(random.Random(1).sample(ok, 5))
need = sorted({t for g in groups for t in G[g]}); print('stream', o['stream'], 'nC', o['nC'], 'groups', groups, 'members', [G[g] for g in groups], flush=True)
t0 = time.time(); pairs = decode_vript(o); print('decode s', round(time.time() - t0, 1), flush=True)
def path_A():
    t0 = time.time(); Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1); VCc = vision_all(S)
    z = np.load(f"{TD4}/{o['stream']}.npz"); W = torch.from_numpy(z['tile'].astype(np.float32)).to(DEV); kends = [int(k) for k in z['kend']]; nT = len(kends)
    soft = proj(W); sd = soft.detach(); SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    SNAP = {}; RAW = [None] * nT; TPOS = [None] * nT
    @torch.no_grad()
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; mpn = maxpos(S, k)
        snap = dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in st_lin.items()}) if any(t in need for t in SIDE_AT[k]) else None
        p = (mpn + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            lm(inputs_embeds=torch.cat([EV[:1], sd[t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
            RAW[t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
            for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
            set_lin(cache, st_lin); TPOS[t] = mpn + 1
            if t in need: SNAP[t] = snap
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    with torch.no_grad(): cache, lay, st = stream100(S, seed, VCc, nsched, nsec, hook=hook)
    del VCc; ts = time.time() - t0
    RK = {li: torch.cat([RAW[t][li][0] for t in range(nT)], 0).detach().requires_grad_(True) for li in FULL}
    RV = {li: torch.cat([RAW[t][li][1] for t in range(nT)], 0).detach().requires_grad_(True) for li in FULL}
    set_kv(cache, masked_kv(cache, lay)); ls = []
    for g in groups:
        l = desc_ce(cache, mp, target_ids(o, G[g]), *sec_mean(RK, RV, [G[g]])); (l / len(groups)).backward(); ls.append(float(l))
    sl = sd.clone().requires_grad_(True); tmpl = fwd(S, 0, P, None)
    for t in need:
        sn = SNAP[t]; set_kv(tmpl, {li: (sn['kv'][li][0].to(DEV), sn['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tmpl, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in sn['lin'].items()})
        N0 = {li: tmpl.layers[li].keys.shape[2] for li in FULL}; p = (TPOS[t] + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        lm(inputs_embeds=torch.cat([EV[:1], sl[t], EV[1:]])[None], position_ids=p, past_key_values=tmpl, use_cache=True)
        outs, grads = [], []
        for li in FULL: outs += [tmpl.layers[li].keys[:, :, N0[li]:], tmpl.layers[li].values[:, :, N0[li]:]]; grads += [RK[li].grad[t:t + 1], RV[li].grad[t:t + 1]]
        torch.autograd.backward(outs, grads)
    soft.backward(sl.grad); del S, cache, RAW, SNAP
    return float(np.mean(ls)), ls, round(time.time() - t0, 1)
def grads(): return {n: p_.grad.detach().float().clone() for n, p_ in proj.named_parameters()}
def cmp(ga, gb):
    num = sum(float((ga[n] - gb[n]).pow(2).sum()) for n in ga); den = sum(float(ga[n].pow(2).sum()) for n in ga)
    return dict(grad_maxabs=max(float((ga[n] - gb[n]).abs().max()) for n in ga), grad_maxabs_ref=max(float(ga[n].abs().max()) for n in ga), grad_rel_l2=(num / den) ** 0.5,
                cos=sum(float((ga[n] * gb[n]).sum()) for n in ga) / (den ** 0.5 * sum(float(gb[n].pow(2).sum()) for n in gb) ** 0.5))
out = {}
t0 = time.time(); R1 = stream_once(o, pairs, seed, snap_all=True); out['onepass_stream'] = dict(R1['info'], sec_total=round(time.time() - t0, 1), host_RSS_GB=round(__import__('resource').getrusage(__import__('resource').RUSAGE_SELF).ru_maxrss / 1e6, 1))
print('ONEPASS stream', json.dumps(out['onepass_stream']), flush=True)
for rnd in (1, 2):
    proj.zero_grad(set_to_none=True); la, lsa, ta = path_A(); gA = grads()
    proj.zero_grad(set_to_none=True); t1 = time.time(); lb, lsb = onepass_loss(R1, o, proj, groups, G); tb = round(time.time() - t1, 1); gB = grads()
    r = dict(round=rnd, loss_A=la, loss_B=lb, loss_absdiff=abs(la - lb), per_group_maxabs=max(abs(a - b) for a, b in zip(lsa, lsb)), sec_A=ta, sec_B_reads_and_writes=tb, **cmp(gA, gB))
    out[f'round{rnd}'] = r; print('CMP', json.dumps(r), flush=True)
    if rnd == 1:
        opt = torch.optim.AdamW(proj.parameters(), lr=1e-4, weight_decay=0.01)
        for n, p_ in proj.named_parameters(): p_.grad = gA[n].to(p_.dtype).clone()
        opt.step(); opt.zero_grad(set_to_none=True); print('updated projector once (AdamW, lr 1e-4, path-A grads)', flush=True)
os.makedirs(f'{B}/results/r104/onepass_check', exist_ok=True); json.dump(out, open(f'{B}/results/r104/onepass_check/check.json', 'w'), indent=1)
print('GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), 'gpu', torch.cuda.get_device_name(0)); print('ALL_DONE', flush=True)
