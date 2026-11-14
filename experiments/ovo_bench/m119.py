"""ovo-119: many segments, no detail store, no video stream; write side frozen; train only the read side.
Write side (never trained here): projector results/r104/warm/final.pt + K/V LoRA of ovo-118 arm L (results/r118/L/final.pt). Every segment is
written separately from the prefix state as in ovo-117/118 (<|vision_start|> + 8 soft + <|vision_end|>, 10 K/V entries in the 6 full-attention
layers), segment t of a stream / video at slot t (positions QMP+1+10t .. QMP+10+10t). The question reads from position QMP+10T+1 (T = segments
written). Uses m118.py (snapshot results/r119/m118_snapshot.py) and through it the m117 definitions snapshot of ovo-118, both exec'd unchanged.
Context: train = the 400 composed streams of ovo-111 (streams_train_askall + streams_train_extra, <= 51 segments, question at the stream end,
all segments present, unmerged), 'other' = the first T segments of a different training stream with >= T segments that does not contain the
question's video (same slots). Validation = 20 streams (209 questions), other = the stream partner mapped by proportion (ovo-111 / ovo-117).
LVBench = all 30-s segments of the video; primary: merged to <= 51 groups (m104lib.groups_for, K/V group means sec_mean); diagnostic: unmerged;
other = next video in data/qsel51.json mapped by proportion to the same slots, merged with the own video's grouping.
Reads per question: none (question only, position QMP+1), nsh (question only at the shifted position QMP+10T+1), own (all groups), other,
swap (own with the evidence group(s) replaced by the other's groups at the same slots), ev (evidence segment(s) only, exactly the ovo-118 read:
m117 evidence rule, slots 0.., position QMP+10n+1); LVBench also ownU / otherU / swapU (unmerged).
Arms: N0 = entries in the ordinary single softmax (m117 read1). G = m111g structure: path 1 = ordinary attention over prefix + own tokens,
path 2 = separate softmax over the section entries with the same query, times a gate per (layer, query head) (6 x 8, zero at the start), added
to path 1; train the 48 gates. GQ = G + rank-16 LoRA on q_proj of the 6 full-attention layers used ONLY for the path-2 query
(q2 = rope(q_norm(query half of q_proj(h) + B A h))), B = 0 at the start; train gates + this LoRA.
Training: batch 16, random cyclic option order; loss = CE(correct letter | own section) + wkl * KL(question-only at the same position || other
section). Batched forward for training (sections right-padded and masked in path 2); validation / evaluation one read at a time."""
import os, sys, json, time, math, random, argparse, contextlib, copy, shutil
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='train'); ap.add_argument('--arm', default='G'); ap.add_argument('--steps', type=int, default=1000); ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--gate_lr', type=float, default=1e-2); ap.add_argument('--lr_q', type=float, default=1e-4); ap.add_argument('--wkl', type=float, default=1.0); ap.add_argument('--seed', type=int, default=119)
ap.add_argument('--val_every', type=int, default=100); ap.add_argument('--out', default='results/r119'); ap.add_argument('--ckpt', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--set', default='lvb')
A9 = ap.parse_args(); HERE = os.path.dirname(os.path.abspath(__file__)); R19 = f'{HERE}/{A9.out}'; os.makedirs(f'{R19}/eval', exist_ok=True)
for _s, _d in ((f'{HERE}/m118.py', f'{R19}/m118_snapshot.py'), (f'{HERE}/results/r118/m117_defs_snapshot.py', f'{R19}/m117_defs_snapshot.py')):
    if not os.path.exists(_d): shutil.copyfile(_s, f'{_d}.{os.getpid()}'); os.replace(f'{_d}.{os.getpid()}', _d)
sys.argv = ['m118.py', '--mode', 'lib', '--out', A9.out]; __file__ = f'{HERE}/m118.py'
exec(compile(open(f'{R19}/m118_snapshot.py').read(), f'{R19}/m118_snapshot.py', 'exec'), globals())     # A = m118's args, args = m117's
import torch.nn as nn
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb
PROJW = load_ck('results/r118/L/final.pt')
for p_ in list(LZ.params()) + list(PROJW.parameters()): p_.requires_grad_(False)
MG.GATE['g'].data.zero_(); MG.GATE['g'].requires_grad_(False); GP = MG.GATE['g']
NKV = KV0[FULL[0]][0].shape[1]; DH = KV0[FULL[0]][0].shape[-1]; HQn = MG.HQ; _gq = torch.Generator().manual_seed(119); QA = {}; QB = {}
for li in FULL:
    _in = lm.layers[li].self_attn.q_proj.in_features; _a = torch.empty(16, _in, dtype=torch.float32); _a.uniform_(-1.0 / math.sqrt(_in), 1.0 / math.sqrt(_in), generator=_gq)
    QA[li] = nn.Parameter(_a.to(DEV), requires_grad=False); QB[li] = nn.Parameter(torch.zeros(HQn * DH, 16, dtype=torch.float32, device=DEV), requires_grad=False)
QP = [QA[li] for li in FULL] + [QB[li] for li in FULL]
# ---------------- gated read (batched or single); layer inputs for the path-2 query LoRA come from a forward pre-hook
R9 = dict(on=False, nb=0, pad=None, probe=None, qlora=False, n0probe=None); HS = {}
def _pre(module, a, kw): HS[module.layer_idx] = (kw.get('hidden_states', a[0] if a else None), kw.get('position_embeddings', a[1] if len(a) > 1 else None))
for li in FULL: lm.layers[li].self_attn.register_forward_pre_hook(_pre, with_kwargs=True)
_prev9 = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def q2_of(module, li, query):
    h, (cos, sin) = HS[li]; qh = torch.chunk(module.q_proj(h).view(*h.shape[:-1], -1, 2 * DH), 2, dim=-1)[0]
    dl = ((h.float() @ QA[li].t()) @ QB[li].t()).view(*h.shape[:-1], HQn, DH)
    q2 = module.q_norm(qh + dl.to(qh.dtype)).transpose(1, 2); return apply_rotary_pos_emb(q2, q2, cos, sin)[0]
def attn119(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (_m9.TRN['on'] and li in FULL): return _prev9(module, query, key, value, attention_mask, **kw)
    b, Hq, nq, d = query.shape; Hk = key.shape[1]; rep = Hq // Hk; nc = key.shape[2] - nq; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    if not R9['on']:
        if R9['n0probe'] is not None:      # explicit attention of the last query token (the one that gives the letter scores); the read itself is unchanged
            a0 = nc - R9['nb']; s = torch.matmul(query[:, :, -1:].reshape(b, Hk, rep, 1, d), key[:, :, None].transpose(-1, -2)).float() * sc_; p = torch.softmax(s, -1).reshape(b, Hq, -1)
            R9['n0probe'][li] = p[0, :, a0:nc].detach().float().cpu()
        return _prev9(module, query, key, value, attention_mask, **kw)
    nb = R9['nb']; a0 = nc - nb; k1 = torch.cat([key[:, :, :a0], key[:, :, nc:]], 2); v1 = torch.cat([value[:, :, :a0], value[:, :, nc:]], 2)
    o1, _ = _prev9(module, query, k1, v1, attention_mask, **kw)
    q2 = q2_of(module, li, query) if R9['qlora'] else query
    s = torch.matmul(q2.reshape(b, Hk, rep, nq, d), key[:, :, a0:nc][:, :, None].transpose(-1, -2)).float() * sc_
    if R9['pad'] is not None: s = s.masked_fill(R9['pad'][:, None, None, None, :], float('-inf'))
    p = torch.softmax(s, -1)
    if R9['probe'] is not None: R9['probe'][li] = p.reshape(b, Hq, nq, nb)[0, :, -1].detach().float().cpu()
    o2 = torch.matmul(p.to(value.dtype), value[:, :, a0:nc][:, :, None]).reshape(b, Hq, nq, d).transpose(1, 2)
    return o1 + (GP[FULL.index(li)].view(1, 1, Hq, 1) * o2.float()).to(o1.dtype), None
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn119
def readY(S_, idl, mps, E=None, pad=None, gated=False):
    b = len(idl); L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, E); _m9.TRN['on'] = True; _m9.TRN['bias'] = {}; _m9.TRN['calls'] = 0; R9['on'] = gated; R9['pad'] = pad
    if gated: R9['nb'] = E[FULL[0]][0].shape[2]
    try:
        p = (torch.as_tensor(mps, device=DEV)[:, None] + 1 + torch.arange(L, device=DEV)[None]).view(1, b, L).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert _m9.TRN['calls'] == NL8, _m9.TRN['calls']
    finally: _m9.TRN['on'] = False; _m9.TRN['bias'] = {}; R9['on'] = False; R9['pad'] = None
    return torch.stack([letters(S_, H[i, len(t) - 1]) for i, t in enumerate(idl)])
@torch.no_grad()
def gread(S_, x, k, mp, E, n): return rnd(readY(S_, [ids_of(S_, x, k)], [mp], E, None, True)[0][:n])
def set_arm(arm): R9['qlora'] = arm == 'GQ'
def ck_state(arm, step): return dict(arm=arm, step=step, gate=GP.detach().float().cpu().clone(), qA={li: QA[li].detach().cpu().clone() for li in FULL}, qB={li: QB[li].detach().cpu().clone() for li in FULL})
def ck_load(path):
    st = torch.load(f'{B}/{path}', map_location='cpu', weights_only=False); GP.data.copy_(st['gate'].to(DEV))
    for li in FULL: QA[li].data.copy_(st['qA'][li].to(DEV)); QB[li].data.copy_(st['qB'][li].to(DEV))
    print('ckpt', path, 'arm', st['arm'], 'step', st['step'], 'gate absmax', float(GP.abs().max()), 'qB absmax', max(float(QB[li].abs().max()) for li in FULL), flush=True); return st
# ---------------- frozen write side: per-segment K/V
@torch.no_grad()
def kv_single(W, slots):
    """one-by-one reference writes (m117 write1, LoRA on) -> {li: (K (n, NKV, 10, d), V)}"""
    soft = PROJW(torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(DEV)); Ks = [write1(soft[j], int(s), True) for j, s in enumerate(slots)]
    return {li: (torch.cat([e[li][0] for e in Ks]), torch.cat([e[li][1] for e in Ks])) for li in FULL}
@torch.no_grad()
def kv_batched(W, slots, chunk=64):
    out = {li: ([], []) for li in FULL}; slots = list(slots)
    for a in range(0, len(W), chunk):
        K = writeX(PROJW(torch.from_numpy(np.ascontiguousarray(W[a:a + chunk], dtype=np.float32)).to(DEV)), slots[a:a + chunk], True)
        for li in FULL: out[li][0].append(K[li][0]); out[li][1].append(K[li][1])
    return {li: (torch.cat(out[li][0]), torch.cat(out[li][1])) for li in FULL}
def flat(KV, n=None): return {li: tuple(T[:n].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in KV[li]) for li in FULL}
def merged(KV, G): return sec_mean({li: KV[li][0] for li in FULL}, {li: KV[li][1] for li in FULL}, G)[0]
def swapped(KO, KX, idx):
    idx = torch.tensor(sorted(idx), device=DEV); o = {}
    for li in FULL: k = KO[li][0].clone(); v = KO[li][1].clone(); k[idx] = KX[li][0][idx]; v[idx] = KX[li][1][idx]; o[li] = (k, v)
    return o
def lvb_ctx(v):
    z = np.load(f'{TL}/{v}.npz'); sp = np.array(z['tiles'], float); W = z['tile'].astype(np.float32); T = len(W); u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
    io = [min(int(t * len(Wu) / T), len(Wu) - 1) for t in range(T)]; KO = kv_single(W, range(T)); KX = kv_single(Wu[io], range(T)); G = groups_for(T)
    return dict(T=T, sp=sp, KO=KO, KX=KX, G=G, W=W, secs=dict(own=merged(KO, G), other=merged(KX, G), ownU=flat(KO), otherU=flat(KX)))
def val_ctx(t):
    s = BYV[t]; W = W_of(s); Wp = W_of(BYV[s['partner']]); T = len(W); io = [min(int(u * len(Wp) / T), len(Wp) - 1) for u in range(T)]; KO = kv_single(W, range(T)); KX = kv_single(Wp[io], range(T))
    return dict(T=T, KO=KO, KX=KX, G=[[t_] for t_ in range(T)], W=W, secs=dict(own=flat(KO), other=flat(KX)))
def ev_of(it, ctx):
    if it['set'] == 'val': return sorted(set(int(a) for a in it['segs']))
    x = it['x']; ea, eb = float(x['ev_a']), float(x['ev_b']); sp = ctx['sp']; hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]
    return [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))] if len(hit) == 0 else [int(a) for a in hit]
@torch.no_grad()
def eval_one(it, ctx, arm, probe=True):
    S_ = it['set']; x = it['x']; n = it['n_opt']; T = ctx['T']; mp = QMP + GWS * T; G = ctx['G']; ev = ev_of(it, ctx); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]; mem_ev = [t for g in evg for t in G[g]]
    secs = dict(ctx['secs']); KS = swapped(ctx['KO'], ctx['KX'], mem_ev); secs['swap'] = merged(KS, G) if S_ == 'lvb' else flat(KS)
    if S_ == 'lvb': secs['swapU'] = flat(swapped(ctx['KO'], ctx['KX'], ev))
    ns = len(it['segs']); so = PROJW(torch.from_numpy(it['Wo']).to(DEV)); Eev = catw([write1(so[j], j, True) for j in range(ns)]); mpE = QMP + GWS * ns
    rd = (lambda k, mp_, E: read1(S_, x, k, mp_, E, {})) if arm == 'N0' else (lambda k, mp_, E: gread(S_, x, k, mp_, E, n)); LG = {}
    for k in range(n):
        LG[f'none@o{k}'] = read1(S_, x, k, QMP); LG[f'nsh@o{k}'] = read1(S_, x, k, mp)
        for w, E in secs.items(): LG[f'{w}@o{k}'] = rd(k, mp, E)
        LG[f'ev@o{k}'] = rd(k, mpE, Eev)
    att = None
    if probe:
        ent = torch.tensor([g * GWS + r for g in evg for r in range(GWS)]); nb = len(G) * GWS; uni = len(ent) / nb
        if arm == 'N0': R9['n0probe'] = {}; R9['nb'] = nb; read1(S_, x, 0, mp, secs['own'], {}); pr = R9['n0probe']; R9['n0probe'] = None
        else: R9['probe'] = {}; gread(S_, x, 0, mp, secs['own'], n); pr = R9['probe']; R9['probe'] = None
        att = dict(uniform=uni, ratio=[[round(float(pr[li][h, ent].sum() / pr[li][h].sum().clamp_min(1e-30)) / uni, 4) for h in range(HQn)] for li in FULL], secmass=[[round(float(pr[li][h].sum()), 5) for h in range(HQn)] for li in FULL])
    return dict(kind='q', set=S_, id=it['id'], video=it['video'], other=it['other'], stem=it.get('stem', it['video']), task=it['task'], gt=int(it['gt']), n_opt=int(n), T=int(T), n_groups=len(G), ev_segs=ev, ev_groups=evg, n_ev1=int(ns), lg=LG, att=att)
# ---------------- training data (sections cached with batched writes)
def train_data(limit=None):
    TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); seen = {}
    for si, s in enumerate(TS):
        for q in s['qs']:
            if q['fmt'] != 'mc': continue
            if q['id'] not in seen or (q.get('is_target', 1) == 1 and seen[q['id']][1].get('is_target', 1) != 1): seen[q['id']] = (si, q)
    use = sorted({si for si, _ in seen.values()}) if limit is None else list(range(limit)); SEC = {}; t0 = time.time()
    for si in use:
        s = TS[si]; W = W_of(s); assert len(W) == s['nT']; KV = kv_batched(W, range(len(W))); SEC[si] = {li: tuple(T.permute(1, 0, 2, 3).reshape(NKV, -1, DH).contiguous() for T in KV[li]) for li in FULL}
    stems = {si: {pc['stem'] for pc in TS[si]['pieces']} for si in use}; nT = {si: TS[si]['nT'] for si in use}; items = []
    for i in sorted(seen):
        si, q = seen[i]
        if si not in SEC: continue
        x = QF[i]; stem = q.get('stem', TS[si]['target']); cand = [sj for sj in use if sj != si and nT[sj] >= nT[si] and stem not in stems[sj] and not (stems[sj] & VAL_STEMS)]
        if x['stem'] in VAL_STEMS or not cand: continue
        items.append(dict(id=i, x=x, si=si, nT=nT[si], gt=int(x['gt']), n=len(x['options']), cand=cand, ev=sorted(set(q['ev_segs']))))
    info = dict(streams=len(use), segments=sum(nT.values()), questions=len(items), distinct_seen=len(seen), sec_cache=round(time.time() - t0, 1), min_candidates=min(len(o['cand']) for o in items), gb=round(torch.cuda.memory_allocated() / 1e9, 1))
    return TS, SEC, items, info
def batch9(step, items, order, bs):
    rng = random.Random(A9.seed * 1000003 + step); rows = []
    for b in range(bs):
        it = items[order[step * bs + b]]; n = it['n']; k = rng.randrange(n); rows.append(dict(ids=ids_of('val', it['x'], k), n=n, gt=(it['gt'] - k) % n, si=it['si'], sj=rng.choice(it['cand']), nT=it['nT'], id=it['id'], k=k))
    return rows
def fwd9(rows, SEC):
    """-> own scores (b, 5), other scores, question-only scores at the same position (no grad)."""
    b = len(rows); Smax = max(R['nT'] for R in rows) * GWS; pad = torch.ones(2 * b, Smax, dtype=torch.bool, device=DEV); E = {li: [torch.zeros(2 * b, NKV, Smax, DH, dtype=torch.bfloat16, device=DEV) for _ in (0, 1)] for li in FULL}
    for r, R in enumerate(rows):
        m = R['nT'] * GWS
        for h, sx in ((0, R['si']), (1, R['sj'])):
            pad[r + h * b, :m] = False
            for li in FULL: E[li][0][r + h * b, :, :m] = SEC[sx][li][0][:, :m]; E[li][1][r + h * b, :, :m] = SEC[sx][li][1][:, :m]
    idl = [R['ids'] for R in rows]; mps = [QMP + GWS * R['nT'] for R in rows]; sc = readY('val', idl + idl, mps + mps, {li: tuple(E[li]) for li in FULL}, pad, True)
    with torch.no_grad(): non = readY('val', idl, mps)
    return sc[:b], sc[b:], non
def loss9(rows, own, oth, non):
    l = 0.0; m = dict(ce=0.0, kl=0.0, own=0, other=0, none=0)
    for j, R in enumerate(rows):
        n, gt = R['n'], R['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1); ce = -lo[gt]; kl = (ln_.exp() * (ln_ - lx)).sum(); l = l + ce + A9.wkl * kl
        m['ce'] += float(ce); m['kl'] += float(kl); m['own'] += int(int(lo.argmax()) == gt); m['other'] += int(int(lx.argmax()) == gt); m['none'] += int(int(ln_.argmax()) == gt)
    return l / len(rows), m
VCTX = {}; NONE9 = {}
def vctx(t):
    if t not in VCTX: VCTX[t] = val_ctx(t)
    return VCTX[t]
@torch.no_grad()
def validate9(step, arm, OUTD, items=None):
    items = items or VALI; t0 = time.time(); c = dict(own=0, other=0, none=0)
    for it in items:
        ctx = vctx(it['video']); mp = QMP + GWS * ctx['T']; n = it['n_opt']
        if it['id'] not in NONE9: NONE9[it['id']] = int(int(np.argmax(read1('val', it['x'], 0, QMP))) == it['gt'])
        c['none'] += NONE9[it['id']]
        for w in ('own', 'other'): c[w] += int(int(np.argmax(gread('val', it['x'], 0, mp, ctx['secs'][w], n))) == it['gt'])
    r = dict(step=step, n=len(items), **c, sec=round(time.time() - t0, 1), job=JOB, gate_absmean=round(float(GP.abs().mean()), 5), gate_absmax=round(float(GP.abs().max()), 5)); print('VAL', json.dumps(r), flush=True)
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
    return r
def train9(arm, nsteps, OUTD, SEC, items, smoke=False):
    os.makedirs(OUTD, exist_ok=True); set_arm(arm); GP.data.zero_(); GP.requires_grad_(True)
    for li in FULL: QB[li].data.zero_()
    for p in QP: p.requires_grad_(arm == 'GQ')
    opt = torch.optim.AdamW([dict(params=[GP], lr=A9.gate_lr, weight_decay=0.0)] + ([dict(params=QP, lr=A9.lr_q, weight_decay=0.01)] if arm == 'GQ' else []))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, A9.steps))))))
    order = make_order(len(items), A9.steps, A9.bs, A9.seed); SP = f'{OUTD}/state.pt'; start = 0
    if os.path.exists(SP) and not smoke:
        st = ck_load(os.path.relpath(SP, B)); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']; print('RESUMED at step', start, flush=True)
    if start == 0 and not smoke: validate9(0, arm, OUTD); torch.save(ck_state(arm, 0), f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); rows = batch9(step, items, order, A9.bs); own, oth, non = fwd9(rows, SEC); l, m = loss9(rows, own, oth, non); l.backward()
        g = dict(gG=gnorm([GP]), gQ=gnorm(QP)); torch.nn.utils.clip_grad_norm_([GP] + (QP if arm == 'GQ' else []), 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, arm=arm, ce=round(m['ce'] / A9.bs, 4), kl=round(m['kl'] / A9.bs, 5), own=m['own'], other=m['other'], none=m['none'], gG=round(g['gG'], 4), gQ=round(g['gQ'], 5), gate_absmean=round(float(GP.abs().mean()), 5),
                 qB_absmax=round(max(float(QB[li].abs().max()) for li in FULL), 6), lr=[round(x, 7) for x in sched.get_last_lr()], sec=round(time.time() - t1, 2), job=JOB, gpu=GPU)
        acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm=arm, step=step + 1, ce=round(float(np.mean([x['ce'] for x in w])), 4), kl=round(float(np.mean([x['kl'] for x in w])), 5), acc_own=round(sum(x['own'] for x in w) / (len(w) * A9.bs), 3),
                  acc_other=round(sum(x['other'] for x in w) / (len(w) * A9.bs), 3), acc_qonly=round(sum(x['none'] for x in w) / (len(w) * A9.bs), 3), gG=r['gG'], gQ=r['gQ'], gate_absmean=r['gate_absmean'], qB_absmax=r['qB_absmax'], sec_step=round(float(np.mean([x['sec'] for x in w])), 2),
                  el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % A9.val_every == 0 and not smoke:
            validate9(step + 1, arm, OUTD); torch.save(ck_state(arm, step + 1), f'{OUTD}/val_step{step + 1}.pt'); torch.save(dict(ck_state(arm, step + 1), opt=opt.state_dict(), sched=sched.state_dict()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    GP.requires_grad_(False)
    for p in QP: p.requires_grad_(False)
@torch.no_grad()
def gate0_check(items, ctxf, where, nq=3):
    """all gates = 0 (query LoRA off): the gated read must equal the question-only read at the same position. Same interleaved order as the smoke."""
    g = GP.detach().clone(); ql = R9['qlora']; GP.data.zero_(); R9['qlora'] = False; eq = 0; n = 0; md = 0.0
    for it in items[:nq]:
        ctx = ctxf(it['video']); mp = QMP + GWS * ctx['T']
        for k in range(it['n_opt']):
            a = gread(it['set'], it['x'], k, mp, ctx['secs']['own'], it['n_opt']); b = read1(it['set'], it['x'], k, mp); n += 1; eq += int(a == b); md = max(md, max(abs(p - q) for p, q in zip(a, b)))
    GP.data.copy_(g); R9['qlora'] = ql
    r = dict(where=where, reads=n, identical=eq, max_diff=md, gpu=GPU, job=JOB, node=os.environ.get('SLURMD_NODENAME', '')); print('GATE0', json.dumps(r), flush=True); open(f'{R19}/gate0_checks.jsonl', 'a').write(json.dumps(r) + '\n'); return r
@torch.no_grad()
def cache_check(ctx, where):
    """cached per-segment K/V vs freshly written ones from the same projector call (3 segments)."""
    soft = PROJW(torch.from_numpy(np.ascontiguousarray(ctx['W'], dtype=np.float32)).to(DEV)); ts = [t for t in (0, 7, 30) if t < ctx['T']]; mx = 0.0
    for t in ts:
        e = write1(soft[t], t, True); mx = max(mx, max(float((e[li][w][0].float() - ctx['KO'][li][w][t].float()).abs().max()) for li in FULL for w in (0, 1)))
    r = dict(where=where, segments=len(ts), max_abs_diff=mx, job=JOB, node=os.environ.get('SLURMD_NODENAME', '')); print('CACHE', json.dumps(r), flush=True); open(f'{R19}/cache_checks.jsonl', 'a').write(json.dumps(r) + '\n')
# ---------------- modes
if A9.mode == 'eval':
    arm = A9.arm; set_arm(arm)
    if arm != 'N0': ck_load(A9.ckpt)
    S_ = A9.set; tag = A9.tag or arm; fo = f'{R19}/eval/{tag}_{S_}.jsonl'; items = LVBI if S_ == 'lvb' else VALI; t0 = time.time(); out = []; cur = None; ctx = None; tw = 0.0; info = []
    done = {json.loads(l)['id'] for l in open(fo + '.part')} if os.path.exists(fo + '.part') else set()
    with open(fo + '.part', 'a') as f:
        for it in items:
            if it['video'] != cur:
                del ctx; torch.cuda.empty_cache(); t1 = time.time(); cur = it['video']; ctx = lvb_ctx(cur) if S_ == 'lvb' else val_ctx(cur); tw += time.time() - t1; info.append(dict(video=cur, T=ctx['T'], groups=len(ctx['G'])))
                if len(info) == 1: cache_check(ctx, f'eval {tag} {S_}'); gate0_check([i_ for i_ in items if i_['video'] == cur], lambda v_: ctx, f'eval {tag} {S_}')
            if it['id'] in done: continue
            f.write(json.dumps(eval_one(it, ctx, arm)) + '\n'); f.flush(); out.append(it['id'])
            if len(out) % 50 == 0: print('Q', tag, S_, len(out), round(time.time() - t0, 1), flush=True)
        f.write(json.dumps(dict(kind='meta', tag=tag, arm=arm, set=S_, ckpt=A9.ckpt, n=len(items), sec=round(time.time() - t0, 1), sec_writes=round(tw, 1), gpu=GPU, job=JOB, videos=info, gate=[[round(float(v), 5) for v in row] for row in GP.detach().cpu()],
                           qB_absmax=max(float(QB[li].abs().max()) for li in FULL))) + '\n')
    os.replace(fo + '.part', fo); print('EVAL', tag, S_, len(items), round(time.time() - t0, 1), flush=True)
elif A9.mode == 'train':
    TS, SEC, items, info = train_data(); print('DATA', json.dumps(info), 'val', len(VALI), 'gpu', GPU, flush=True); json.dump(info, open(f'{R19}/data_info_{A9.arm}.json', 'w'))
    gate0_check(VALI, vctx, f'train {A9.arm}'); train9(A9.arm, A9.steps, f'{R19}/{A9.arm}', SEC, items); torch.save(ck_state(A9.arm, A9.steps), f'{R19}/{A9.arm}/final.pt'); print('TRAIN_DONE', flush=True)
elif A9.mode == 'smoke':
    CH = dict(gpu=GPU, job=JOB); t00 = time.time()
    # (1) write side = ovo-118 arm L: evidence-only N0 read vs results/r118/eval/L_final_lvb.jsonl; LVBench group counts
    REF = {r['id']: r for r in map(json.loads, open(f'{B}/results/r118/eval/L_final_lvb.jsonl')) if r['kind'] == 'q'}; v0 = VALL[-1]; t1 = time.time(); ctx = lvb_ctx(v0); CH['sec_lvb_ctx'] = round(time.time() - t1, 1); its = [it for it in LVBI if it['video'] == v0][:6]
    t1 = time.time(); R0 = [eval_one(it, ctx, 'N0') for it in its]; CH['sec_per_q_lvb_N0'] = round((time.time() - t1) / len(its), 2)
    CH['ev_only_vs_ovo118_L_final'] = dict(reads=sum(it['n_opt'] for it in its), max_diff=max(max(abs(a - b) for a, b in zip(r['lg'][f'ev@o{k}'], REF[r['id']]['lg'][f'own@o{k}'])) for r in R0 for k in range(r['n_opt'])),
                                           choice_differs=sum(int(np.argmax(r['lg'][f'ev@o{k}']) != np.argmax(REF[r['id']]['lg'][f'own@o{k}'])) for r in R0 for k in range(r['n_opt'])))
    CH['lvb_groups'] = [dict(video=v, T=int(len(np.load(f'{TL}/{v}.npz')['tile'])), groups=len(groups_for(int(len(np.load(f'{TL}/{v}.npz')['tile'])))), max_group=max(len(g) for g in groups_for(int(len(np.load(f'{TL}/{v}.npz')['tile']))))) for v in VALL]
    # (2) cached one-by-one K/V vs freshly written; batched K/V (training cache) vs one-by-one
    fr = kv_single(ctx['W'][[0, 7, 30]], [0, 7, 30]); CH['cache_vs_fresh_single_maxabs'] = max(float((fr[li][w].float() - ctx['KO'][li][w][[0, 7, 30]].float()).abs().max()) for li in FULL for w in (0, 1))
    kb = kv_batched(ctx['W'], range(ctx['T'])); CH['batched_vs_single_rel'] = float(np.mean([float((kb[li][w].float() - ctx['KO'][li][w].float()).norm() / ctx['KO'][li][w].float().norm()) for li in FULL for w in (0, 1)]))
    # (3) gates = 0: gated read == question only at the same position; (4) attn119 vs m111g.attnG with random gates; (5) GQ with B = 0 == G, B != 0 differs
    x = its[0]['x']; mp = QMP + GWS * ctx['T']; E = ctx['secs']['own']; eq0 = 0; nrd = 0
    for it in its[:3]:
        for k in range(4): a = gread('lvb', it['x'], k, mp, E, 4); b = read1('lvb', it['x'], k, mp); nrd += 1; eq0 += int(a == b)
    CH['gates0_equals_question_only_shifted'] = f'{eq0}/{nrd}'
    GP.data.copy_((torch.rand(GP.shape, generator=torch.Generator().manual_seed(1)) * 0.6 - 0.3).to(DEV)); d = 0.0; d5 = 0.0; d6 = 0.0
    for it in its[:3]:
        for k in range(4):
            a = gread('lvb', it['x'], k, mp, E, 4); b = read1('lvb', it['x'], k, mp, E, zero_bias(E)); d = max(d, max(abs(p - q) for p, q in zip(a, b)))
            set_arm('GQ'); c_ = gread('lvb', it['x'], k, mp, E, 4); d5 = max(d5, max(abs(p - q) for p, q in zip(a, c_)))
            for li in FULL: QB[li].data.normal_(0, 0.02, generator=None)
            e_ = gread('lvb', it['x'], k, mp, E, 4); d6 = max(d6, max(abs(p - q) for p, q in zip(a, e_)))
            for li in FULL: QB[li].data.zero_()
            set_arm('G')
    CH['attn119_vs_m111g_random_gates_maxdiff'] = d; CH['GQ_B0_vs_G_maxdiff'] = d5; CH['GQ_Bnonzero_vs_G_maxdiff'] = d6; GP.data.zero_(); print('SM1', json.dumps({k: v for k, v in CH.items() if k != 'lvb_groups'}), flush=True)
    t1 = time.time(); RG = [eval_one(it, ctx, 'G') for it in its[:3]]; CH['sec_per_q_lvb_G'] = round((time.time() - t1) / 3, 2); del ctx; torch.cuda.empty_cache()
    # (6) training: batched gated read vs one-by-one (random gates), gradients, timing
    TS, SEC, items, info = train_data(limit=40); CH['data40'] = info; order = make_order(len(items), A9.steps, A9.bs, A9.seed); rows = batch9(0, items, order, A9.bs)
    GP.data.copy_((torch.rand(GP.shape, generator=torch.Generator().manual_seed(2)) * 0.6 - 0.3).to(DEV)); set_arm('G')
    with torch.no_grad(): own, oth, non = fwd9(rows, SEC)
    d = 0.0; dn = 0.0; fl = 0
    for j, R in enumerate(rows):
        E1 = {li: tuple(T[None, :, :R['nT'] * GWS] for T in SEC[R['si']][li]) for li in FULL}; mp_ = QMP + GWS * R['nT']
        with torch.no_grad(): a = readY('val', [R['ids']], [mp_], E1, None, True)[0]; b = readY('val', [R['ids']], [mp_])[0]
        d = max(d, float((a - own[j]).abs().max())); dn = max(dn, float((b - non[j]).abs().max())); fl += int(int(a[:R['n']].argmax()) != int(own[j][:R['n']].argmax()))
    CH['batched_vs_single_gated_read'] = dict(rows=len(rows), max_diff_own=d, max_diff_qonly=dn, choice_differs=fl); GP.data.zero_()
    for arm in ('G', 'GQ'):
        t1 = time.time(); train9(arm, 8, f'{R19}/smoke_{arm}', SEC, items, smoke=True); CH[f'sec_8steps_{arm}'] = round(time.time() - t1, 1); CH[f'gate_absmax_{arm}'] = float(GP.abs().max()); CH[f'qB_absmax_{arm}'] = max(float(QB[li].abs().max()) for li in FULL); CH[f'gb_{arm}'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    t1 = time.time(); set_arm('GQ'); CH['val20'] = validate9(8, 'GQ', None, VALI[:20]); CH['sec_val20_incl_ctx'] = round(time.time() - t1, 1); CH['sec_total'] = round(time.time() - t00, 1)
    json.dump(CH, open(f'{R19}/smoke_checks.json', 'w'), indent=1); print('SMOKE', json.dumps({k: v for k, v in CH.items() if k != 'lvb_groups'}), flush=True); print('GROUPS', json.dumps(CH['lvb_groups']), flush=True)
print('ALL_DONE9', flush=True)
