"""ovo-82 (2026-11-06): encode-window sweep on LVBench long videos (ovo-51's 20 videos / 314 q).
Whole video kept (full KV, no eviction; 2 fps, 1-s chunks, 98-112 visual tokens, 48-chunk block prefill, patched DeltaNet via m38lib/memc3).
Only during encoding, the 8 full-attention layers get a window: each token sees the prefix + the last W chunks (current included).
Conditions: unl (explicit causal, SDPA, reference), flash (original flash path = ovo-65 F, noise floor), w600, w120, w30, w9.
Reading: question suffix over all keys, original flash path, 4 letter scores (lscore). Vision features computed once per video.
Implementation: per query piece (<=1024 tokens) keys = prefix + [start of chunk (cmin-W+1), causal end], explicit mask, SDPA per KV group."""
import os, sys, json, time, math, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--videos', default='')
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--conds', default='unl,flash,w600,w120,w30,w9')
ap.add_argument('--piece', type=int, default=1024)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m38lib import *
import torch, numpy as np, torch.nn.functional as Fn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from torch.nn.attention import sdpa_kernel, SDPBackend
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/v', exist_ok=True); os.makedirs(f'{OD}/kv', exist_ok=True)
SEL = json.load(open(f'{B}/data/qsel51.json')); VALL = SEL['videos']
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
vids = args.videos.split(',') if args.videos else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
WIN = {'unl': None, 'flash': None, 'w600': 600, 'w120': 120, 'w30': 30, 'w9': 9}
CONDS = [x for x in args.conds.split(',') if x]; assert CONDS[0] == 'unl'
def R4(t): return [round(float(u), 4) for u in t]
# ---------------- window attention for full-attention layers (encoding only)
MK = dict(on=False, W=None, cid=None, P=None, sp=None, calls=0, check=None, view_ok=None)
_oatt = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def _sdpa_g(q, k, v, m, sc):
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        return Fn.scaled_dot_product_attention(q, k, v, attn_mask=m, scale=sc)
def attn82(module, query, key, value, attention_mask, **kw):
    if not (MK['on'] and module.layer_idx in FULL): return _oatt(module, query, key, value, attention_mask, **kw)
    nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; dev = query.device; P = MK['P']; W = MK['W']; cid = MK['cid']; sp = MK['sp']
    sc_ = kw.get('scaling', None) or module.scaling; Hq, Hk = query.shape[1], key.shape[1]; rep = Hq // Hk
    out = torch.empty(1, nq, Hq, query.shape[-1], dtype=query.dtype, device=dev); MK['calls'] += 1
    for qa in range(0, nq, args.piece):
        qb = min(nq, qa + args.piece); e = nc + qb; ci = cid[nc + qa:nc + qb]; cmin = int(ci.min())
        lo = P if (W is None or cmin < 0) else sp[max(0, cmin - W + 1)][0]
        if lo > P:
            kpos = torch.cat([torch.arange(P, device=dev), torch.arange(lo, e, device=dev)])
            Ks = torch.cat([key[:, :, :P], key[:, :, lo:e]], 2); Vs = torch.cat([value[:, :, :P], value[:, :, lo:e]], 2)
        else:
            kpos = torch.arange(e, device=dev); Ks = key[:, :, :e]; Vs = value[:, :, :e]
        ok = kpos[None, :] <= torch.arange(nc + qa, nc + qb, device=dev)[:, None]
        if W is not None:
            kc = cid[kpos]; ok = ok & ((kc[None, :] < 0) | (ci[:, None] - kc[None, :] < W))
        m = torch.zeros(qb - qa, len(kpos), dtype=query.dtype, device=dev).masked_fill(~ok, float('-inf'))[None, None]
        for g in range(Hk):
            qg = query[:, g * rep:(g + 1) * rep, qa:qb]; kg = Ks[:, g:g + 1].expand(-1, rep, -1, -1); vg = Vs[:, g:g + 1].expand(-1, rep, -1, -1)
            if MK['view_ok'] is not False:
                try: o = _sdpa_g(qg, kg, vg, m, sc_); MK['view_ok'] = True
                except RuntimeError as ex:
                    print('expand view rejected, using contiguous:', str(ex)[:200], flush=True); MK['view_ok'] = False
            if MK['view_ok'] is False: o = _sdpa_g(qg, kg.contiguous(), vg.contiguous(), m, sc_)
            out[0, qa:qb, g * rep:(g + 1) * rep] = o[0].transpose(0, 1)
        del m, ok
    ck = MK['check']
    if ck is not None and module.layer_idx == ck['layer'] and nc > P:
        ck['n'] = ck.get('n', 0) + 1
        if ck['n'] % ck['every'] == 1 or nk == sp[-1][1]: ck.setdefault('blocks', []).append(manual_check(query, key, value, sc_, nc, nk, out))
    return out, None
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn82
@torch.no_grad()
def manual_check(q, k, v, scale, nc, nk, out):
    """independent window from spans over ALL keys (no slicing): queries of the last chunk in this block."""
    sp = MK['sp']; W = MK['W']; P = MK['P']; kl = max(j for j, (a, b) in enumerate(sp) if b <= nk); a, b = sp[kl]; dev = q.device
    qi = torch.arange(a, b, device=dev); rep = q.shape[1] // k.shape[1]; j = torch.arange(nk, device=dev)[None]; causal = j <= qi[:, None]
    lo = sp[max(0, kl - W + 1)][0] if W is not None else 0; win = causal & ((j < P) | (j >= lo)); num = 0.0; den = 0.0; outs = []
    for g in range(k.shape[1]):
        kk = k[0, g].float(); vv = v[0, g].float(); s = (q[0, g * rep:(g + 1) * rep][:, qi - nc].float() @ kk.T) * scale
        pc = torch.softmax(s.masked_fill(~causal[None], float('-inf')), -1); outs.append(float((pc * (~win).float()[None]).sum(-1).mean())); del pc
        o = torch.softmax(s.masked_fill(~win[None], float('-inf')), -1) @ vv; del s
        ref = out[0][qi - nc][:, g * rep:(g + 1) * rep].float().transpose(0, 1); num += float((o - ref).norm() ** 2); den += float(ref.norm() ** 2)
    return dict(relerr=round(math.sqrt(num / den), 5), outside_mass_causal=round(float(np.mean(outs)), 4), chunk=kl, nk=nk)
# ---------------- encoding / reading
def cpu_full(v):
    V = Vid(v, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
pre_q, post_q = qprefix()
@torch.no_grad()
def encode(S, VCc, W, sdpa, check=None):
    MK.update(on=sdpa, W=W, cid=S['cid'], P=S['P'], sp=S['spans'], calls=0, check=check)
    try:
        sp = S['spans']; n = len(sp); cache = fwd(S, 0, S['P'], None); nb = 0
        for i in range(0, n, 48):
            ks = list(range(i, min(i + 48, n)))
            for k in ks: S['VC'][k] = VCc[k].to(DEV, non_blocking=True)
            cache = fwd(S, sp[ks[0]][0], sp[ks[-1]][1], cache, ks); nb += 1
            for k in ks: S['VC'].pop(k, None)
        if sdpa: assert MK['calls'] == len(FULL) * (1 + nb), (MK['calls'], nb)
        assert cache.layers[FULL[0]].keys.shape[2] == sp[-1][1]
    finally: MK.update(on=False, check=None)
    return cache
@torch.no_grad()
def read(cache, mp, sid):
    st = lin_states(cache); orig = kv_of(cache)
    try:
        L = len(sid); e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        hn = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[0, -1]
        return lscore(hn).cpu(), hn.float().cpu()
    finally: set_kv(cache, orig); set_lin(cache, st)
@torch.no_grad()
def kvrel(ca, ref, cid, nC):
    """(8, 2, nC) float16: per chunk mean over tokens of ||dK||/||K|| (and V), head-averaged, vs ref."""
    res = np.zeros((len(FULL), 2, nC), np.float16); m = cid >= 0; idx = cid[m]; cnt = torch.bincount(idx, minlength=nC).float()
    for a_, li in enumerate(FULL):
        for b_, (X, Y) in enumerate(((ca.layers[li].keys, ref[li][0]), (ca.layers[li].values, ref[li][1]))):
            rel = ((X[0].float() - Y[0].float()).norm(dim=-1) / Y[0].float().norm(dim=-1).clamp_min(1e-6)).mean(0)
            res[a_, b_] = (torch.zeros(nC, device=rel.device).index_add_(0, idx, rel[m]) / cnt).cpu().numpy().astype(np.float16)
    return res
def one_video(v, Bc):
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; sp = S['spans']; nC = len(sp); P = S['P']; N = sp[-1][1]; mp = maxpos(S, nC - 1)
    cid = torch.full((N,), -1, dtype=torch.long, device=DEV)
    for k, (a, b) in enumerate(sp): cid[a:b] = k
    S['cid'] = cid; qs = qof(v); sids = {i: suffix(QALL[i], post_q) for i in qs}
    VCc = {}; tim = {}; t1 = time.time()
    for i in range(0, nC, 48):
        ks = list(range(i, min(i + 48, nC))); visb(S, ks)
        for k in ks: VCc[k] = S['VC'].pop(k).cpu()
    tim['vision'] = round(time.time() - t1, 1)
    RES = {i: {} for i in qs}; FIN = {i: {} for i in qs}; chk = {}; KV = {}; ref = None; gb = {}
    for name in CONDS:
        W = WIN[name]; sd = name != 'flash'; ck = dict(layer=7, every=15) if (args.smoke and sd) else None
        torch.cuda.reset_peak_memory_stats(); t1 = time.time(); cache = encode(S, VCc, W, sd, ck); tim[name + '_enc'] = round(time.time() - t1, 1)
        t1 = time.time()
        for i in qs:
            lg, hn = read(cache, mp, sids[i]); RES[i][name] = R4(lg); FIN[i][name] = hn
        tim[name + '_read'] = round(time.time() - t1, 1)
        if ck is not None: chk[name + '_manual'] = ck.get('blocks', [])
        if name == 'unl': ref = {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in FULL}
        else:
            KV[name] = kvrel(cache, ref, cid, nC)
            chk[name + '_L3_equal'] = bool(torch.equal(cache.layers[3].keys, ref[3][0]) and torch.equal(cache.layers[3].values, ref[3][1]))
            chk[name + '_all_equal'] = bool(all(torch.equal(cache.layers[li].keys, ref[li][0]) for li in FULL))
            if W is not None:
                e = sp[min(W, nC) - 1][1]
                chk[name + '_L7_prewin_equal'] = bool(torch.equal(cache.layers[7].keys[:, :, :e], ref[7][0][:, :, :e]))
                chk[name + '_L7_postwin_differs'] = bool(not torch.equal(cache.layers[7].keys[:, :, e:], ref[7][0][:, :, e:])) if nC > W else None
        gb[name] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)
        del cache; torch.cuda.empty_cache()
        print('  ', v, name, 'enc', tim[name + '_enc'], 'read', tim[name + '_read'], 'peakGB', gb[name], flush=True)
    np.savez_compressed(f'{OD}/kv/{v}.npz', **KV)
    rows = []
    for i in qs:
        x = QALL[i]
        cosd = {nm: round(float(1 - Fn.cosine_similarity(FIN[i][nm], FIN[i]['unl'], dim=0)), 6) for nm in CONDS if nm != 'unl'}
        rows.append(dict(kind='q', id=i, video=v, task=x['task'], gt=x['gt'], nC=nC, dur=x['duration'], ev_a=x['ev_a'], ev_b=x['ev_b'], lg=RES[i], cosd=cosd))
    vrow = dict(kind='video', video=v, nC=nC, P=P, N=N, sec=tim, peak_gb=gb, chk=chk, sec_total=round(time.time() - t0, 1), smoke=args.smoke,
                gpu=torch.cuda.get_device_name(0), view_ok=MK['view_ok'])
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    print(v, 'chunks', nC, 'N', N, 'times', tim, 'total', vrow['sec_total'], flush=True)
    if args.smoke: print('CHK', json.dumps(chk), flush=True)
    del S, VCc, ref; torch.cuda.empty_cache()
print('part', args.part, 'videos', vids, 'gpu', torch.cuda.get_device_name(0), flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)

