"""ovo-118 single-segment QA training (offline, batched, two arms). No video stream, no detail store, no other segments.
Read path = ovo-117 (m117.py definitions section, snapshot results/r118/m117_defs_snapshot.py, exec'd unchanged): prompt prefix pq -> prefix state;
each evidence segment j (WeMM-Embedding-2B 30-s vector -> Proj100 -> 8 soft tokens) written as <|vision_start|> + 8 soft + <|vision_end|> from the
prefix state at positions QMP+1+10j..QMP+10+10j; only those 10 K/V entries of the 6 full-attention layers are kept (DeltaNet state = prefix state);
the question reads prefix + n segments' K/V from position QMP+10n+1; question only = prefix alone from QMP+1.
Prompts / letter scores (m117 ids_of): VideoMarathon train + validation = m106lib.prompt_ids (letters LET5); LVBench = m38lib.suffix + lscore.
Evidence segments: m117 rule (validation/train: ev_segs of the question in its stream; LVBench: 30-s segments overlapping [ev_a, ev_b], none ->
nearest centre; more than --maxseg (8) -> taken evenly). Other video at evaluation: m117 rule (LVBench next video in qsel51, validation the stream
partner, same relative position, same count).
K/V LoRA (m110lora, rank 16, alpha 16, k_proj/v_proj of layers 3/7/11/15/19/23) active ONLY in the segment writes; A re-initialised with
m110lora's rule (seed 110), B = 0 (m117's definitions load the ovo-111 LoRA; it is overwritten here before anything runs).
Training (batch 16, both arms same data order / option orders / negatives): per question a random cyclic option order k;
 own: evidence segment(s) -> cross-entropy on the correct letter (softmax over the question's n option letters);
 negative: same prompt with the same number of segments of a random DIFFERENT training video -> KL(question-only || model), question-only =
 same prompt with no segment entries (no grad, computed in the same step). loss = CE_own + wkl * KL_neg.
Arms: L = projector frozen (results/r104/warm/final.pt, eval mode) + LoRA; PL = projector (train mode, dropout 0.1 as m104h) + LoRA.
AdamW: projector lr 3e-4 wd 0.01 warm-up 20 (m104h); LoRA lr 1e-4 wd 0.01 warm-up 10 (m111t); both cosine to 0.1x; grad clip 1.0.
Gradient-mode reads use a batched explicit attention (attn118 = m90lib.attn90's explicit branch with the batch dimension kept; attn90's own
explicit branch only handles batch 1); no-grad reads (validation, evaluation, question-only target) use m90lib's SDPA path as m117.
EVALUATION AND VALIDATION ARE PER QUESTION, ONE READ AT A TIME, with m117's reference functions write1 / read1 (= m117 run_q(batched=False),
m106lib.qa_read / m90lib.qpass), LoRA on in the writes. Batched reads differ from these by bf16 rounding amplified through the segment entries
(results/r118/diag_checks.json), so the batched forward (fwd) is used for training only (--fwd batch); --fwd single = per-sample forwards with
the reference path (write1g / qa_read with grad) and gradient accumulation. --mode gcheck compares the two gradients on one batch.
Every validation point saves results/r118/<arm>/val_step<N>.pt (LoRA, and the projector for PL) and state.pt (resume)."""
import os, sys, json, time, math, random, argparse, contextlib, copy
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='train'); ap.add_argument('--arm', default='L'); ap.add_argument('--steps', type=int, default=1000)
ap.add_argument('--bs', type=int, default=16); ap.add_argument('--lr_proj', type=float, default=3e-4); ap.add_argument('--lr_lora', type=float, default=1e-4); ap.add_argument('--wkl', type=float, default=1.0)
ap.add_argument('--val_every', type=int, default=100); ap.add_argument('--seed', type=int, default=118); ap.add_argument('--maxseg', type=int, default=8); ap.add_argument('--out', default='results/r118')
ap.add_argument('--ckpt', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--sets', default='lvb,val,cap'); ap.add_argument('--eval0', type=int, default=0); ap.add_argument('--qchunk', type=int, default=8); ap.add_argument('--fwd', default='batch'); ap.add_argument('--name', default='')
A = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); R18 = f'{HERE}/{A.out}'; os.makedirs(f'{R18}/eval', exist_ok=True); SNAP = f'{R18}/m117_defs_snapshot.py'
if not os.path.exists(SNAP):
    _s = open(f'{HERE}/m117.py').read(); _c = _s.index('# ---------------- in-job checks'); open(f'{SNAP}.{os.getpid()}', 'w').write(_s[:_c]); os.replace(f'{SNAP}.{os.getpid()}', SNAP)
sys.argv = ['m117.py', '--projs', 'P1', '--maxseg', str(A.maxseg), '--smoke_n', '0', '--out', A.out]
exec(compile(open(SNAP).read(), SNAP, 'exec'), globals())          # defines lm, PROJ, setB, readB, run_q, lvb_items, val_items, ids_of, ... (args = m117's)
import torch.nn.functional as F2
JOB = os.environ.get('SLURM_JOB_ID', 'local')
for p_ in model.parameters(): p_.requires_grad_(False)
def lora_reinit():
    g = torch.Generator().manual_seed(110)
    for li in FULL:
        for nm in ('k_proj', 'v_proj'):
            m = LZ.LORA['mods'][f'{li}.{nm}']; a = torch.empty(m.r, m.base.in_features, dtype=torch.float32); a.uniform_(-1.0 / math.sqrt(m.base.in_features), 1.0 / math.sqrt(m.base.in_features), generator=g)
            m.A.data.copy_(a.to(m.A.device)); m.B.data.zero_()
    for p in LZ.params(): p.requires_grad_(True)
lora_reinit()
# ---------------- batched explicit attention for gradient-mode reads
_prevA = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn118(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (_m9.TRN['on'] and li in FULL and torch.is_grad_enabled() and query.shape[0] > 1 and _m9.TRN['bias'].get(li) is None and not MG.HM): return _prevA(module, query, key, value, attention_mask, **kw)
    b, Hq, nq, d = query.shape; Hk, nk = key.shape[1], key.shape[2]; nc = nk - nq; rep = Hq // Hk
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(j > nc + i, float('-inf'))
    _m9.TRN['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    s = torch.matmul(query.view(b, Hk, rep, nq, d), key[:, :, None].transpose(-1, -2)).float() * sc_ + m
    p = torch.softmax(s, -1); del s
    o = torch.matmul(p.to(value.dtype), value[:, :, None]).reshape(b, Hq, nq, d)
    return o.transpose(1, 2).contiguous(), None
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn118
# ---------------- write / read with or without grad (= m117 writeB / readB without the no_grad decorator, scores returned as tensors)
def writeX(soft, slots, lora=True):
    n = soft.shape[0]; setB(n); e = torch.cat([EV[:1][None].expand(n, -1, -1), soft, EV[1:][None].expand(n, -1, -1)], 1)
    p = (QMP + 1 + GWS * torch.as_tensor(slots, device=DEV)[:, None] + torch.arange(GWS, device=DEV)[None]).view(1, n, GWS).expand(3, n, GWS)
    with (LZ.on() if lora else contextlib.nullcontext()): lm(inputs_embeds=e, position_ids=p, past_key_values=TB, use_cache=True)
    return {li: (TB.layers[li].keys[:, :, N0[li]:].clone(), TB.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
def letters(S_, h):
    if S_ == 'lvb': return lscore(h)
    g = model.lm_head(h[None]).float()[0]; return torch.stack([torch.logsumexp(g[LET5[i]], -1) for i in range(5)])
def readX(S_, idl, mp, E=None):
    b = len(idl); L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, E); _m9.TRN['on'] = True; _m9.TRN['bias'] = {}; _m9.TRN['calls'] = 0
    try:
        p = (mp + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert _m9.TRN['calls'] == NL8, _m9.TRN['calls']
    finally: _m9.TRN['on'] = False; _m9.TRN['bias'] = {}
    return torch.stack([letters(S_, H[i, len(t) - 1]) for i, t in enumerate(idl)])
def fwd(S_, rows, proj, lora=True):
    """rows: dict(ids, Wo (ns, 2048), Wx (ns, 2048), wid). Grouped by ns; each distinct wid written once (own + other). Yields
    (row indices, own scores, other scores, question-only scores (no grad))."""
    by = {}
    for r, R in enumerate(rows): by.setdefault(len(R['Wo']), []).append(r)
    for ns, idx in sorted(by.items()):
        wids = []
        for r in idx:
            if rows[r]['wid'] not in wids: wids.append(rows[r]['wid'])
        U = len(wids); first = {rows[r]['wid']: r for r in reversed(idx)}
        Wc = np.concatenate([rows[first[w]]['Wo'] for w in wids] + [rows[first[w]]['Wx'] for w in wids]).astype(np.float32)
        K = writeX(proj(torch.from_numpy(Wc).to(DEV)), list(range(ns)) * (2 * U), lora)
        sec = {li: tuple(T.view(2 * U, ns, T.shape[1], GWS, T.shape[-1]).permute(0, 2, 1, 3, 4).reshape(2 * U, T.shape[1], GWS * ns, T.shape[-1]) for T in K[li]) for li in FULL}
        io = torch.tensor([wids.index(rows[r]['wid']) for r in idx], device=DEV); ii = torch.cat([io, io + U]); g = len(idx)
        idl = [rows[r]['ids'] for r in idx]; sc = readX(S_, idl + idl, QMP + GWS * ns, {li: (sec[li][0][ii], sec[li][1][ii]) for li in FULL})
        with torch.no_grad(): non = readX(S_, idl, QMP)
        yield idx, sc[:g], sc[g:], non
# ---------------- per-sample reference path with grad (m117 write1 / m106lib.qa_read; batch 1 -> m90lib.attn90's own explicit attention)
def write1g(soft, j):
    reset(c0); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (QMP + 1 + GWS * j + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=c0, use_cache=True)
    E = {li: (c0.layers[li].keys[:, :, N0[li]:].clone(), c0.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}; reset(c0); return E
def catw(Ks): return {li: tuple(torch.cat([e[li][w] for e in Ks], 2) for w in (0, 1)) for li in FULL}
def fwd_single(S_, rows, proj, lora=True):
    assert S_ == 'val'
    for r, R in enumerate(rows):
        ns = len(R['Wo']); mpS = QMP + GWS * ns; so, sx = proj(torch.from_numpy(R['Wo']).to(DEV)), proj(torch.from_numpy(R['Wx']).to(DEV))
        Eo = catw([write1g(so[j], j) for j in range(ns)]); Ex = catw([write1g(sx[j], j) for j in range(ns)])
        reset(c0); own = qa_read(c0, mpS, R['q'], Eo, {})[1]; reset(c0); oth = qa_read(c0, mpS, R['q'], Ex, {})[1]
        with torch.no_grad(): reset(c0); non = qa_read(c0, QMP, R['q'])[1]
        reset(c0); yield [r], own[None], oth[None], non[None]
@torch.no_grad()
def eval_single(it, proj, allk=True, none=True):
    """= m117 run_q(it, batched=False) with this projector and the LoRA on in the writes."""
    S_ = it['set']; x = it['x']; n = it['n_opt']; ns = len(it['segs']); mpS = QMP + GWS * ns; LG = {}
    so, sx = proj(torch.from_numpy(it['Wo']).to(DEV)), proj(torch.from_numpy(it['Wx']).to(DEV))
    Eo = catw([write1(so[j], j, True) for j in range(ns)]); Ex = catw([write1(sx[j], j, True) for j in range(ns)])
    for k in (range(n) if allk else [0]):
        if none: LG[f'none@o{k}'] = read1(S_, x, k, QMP)
        LG[f'own@o{k}'] = read1(S_, x, k, mpS, Eo, {}); LG[f'other@o{k}'] = read1(S_, x, k, mpS, Ex, {})
    return LG
# ---------------- data
VALI = val_items(); LVBI = [it for v in VALL for it in lvb_items(v)]
VAL_STEMS = {pc['stem'] for s in VS for pc in s['pieces']} | {it['stem'] for it in VALI}
def train_items():
    TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); seen = {}; STW = {}
    for si, s in enumerate(TS):
        for pc in s['pieces']:
            if pc['stem'] not in STW or pc['nseg'] > len(STW[pc['stem']]): STW[pc['stem']] = tiles(pc)
        for q in s['qs']:
            if q['fmt'] != 'mc': continue
            if q['id'] not in seen or (q.get('is_target', 1) == 1 and seen[q['id']][1].get('is_target', 1) != 1): seen[q['id']] = (si, q)
    out = []; WC = {}
    for i in sorted(seen):
        si, q = seen[i]; s = TS[si]
        if si not in WC: WC[si] = W_of(s)
        W = WC[si]; ix, ntot = evsel(sorted(set(q['ev_segs']))); x = QF[i]; stem = q.get('stem', s['target'])
        out.append(dict(id=i, x=x, stem=stem, gt=int(x['gt']), n=len(x['options']), Wo=W[ix], n_ev=ntot))
    leak = sorted(set(STW) & VAL_STEMS); qleak = [o['id'] for o in out if o['stem'] in VAL_STEMS]
    for st in leak: STW.pop(st)
    out = [o for o in out if o['stem'] not in VAL_STEMS]
    return out, STW, dict(train_questions=len(out), train_videos=len({o['stem'] for o in out}), neg_pool_videos=len(STW), pool_videos_removed_val=len(leak), questions_removed_val=len(qleak),
                          n_ev=dict(sorted(__import__('collections').Counter(len(o['Wo']) for o in out).items())), n_opt=dict(sorted(__import__('collections').Counter(o['n'] for o in out).items())))
def make_order(n, nsteps, bs, seed):
    o = []
    for e in range(int(math.ceil(nsteps * bs / n)) + 1):
        a = list(range(n)); random.Random(seed * 1000 + e).shuffle(a); o += a
    return o
def batch(step, TR, STW, order, bs):
    rng = random.Random(A.seed * 1000003 + step); STEMS = sorted(STW); rows = []
    for b in range(bs):
        it = TR[order[step * bs + b]]; n = it['n']; k = rng.randrange(n); ns = len(it['Wo'])
        while True:
            st2 = rng.choice(STEMS)
            if st2 != it['stem']: break
        W2 = STW[st2]; s0 = rng.randrange(len(W2)); Wx = W2[[(s0 + t) % len(W2) for t in range(ns)]]
        rows.append(dict(ids=ids_of('val', it['x'], k), q=mcq(it['x'], k), Wo=it['Wo'], Wx=Wx, wid=b, n=n, gt=(it['gt'] - k) % n, id=it['id'], k=k, neg=st2))
    return rows
# ---------------- evaluation
def eval_items(items, proj, allk=True):
    rows = []
    for u, it in enumerate(items):
        for k in (range(it['n_opt']) if allk else [0]): rows.append(dict(u=u, k=k, ids=ids_of(it['set'], it['x'], k), Wo=it['Wo'], Wx=it['Wx'], wid=u, n=it['n_opt']))
    LG = [dict() for _ in items]
    with torch.no_grad():
        for idx, own, oth, non in fwd(items[0]['set'], rows, proj):
            for j, r in enumerate(idx):
                R = rows[r]; n = R['n']; LG[R['u']][f"none@o{R['k']}"] = rnd(non[j][:n]); LG[R['u']][f"own@o{R['k']}"] = rnd(own[j][:n]); LG[R['u']][f"other@o{R['k']}"] = rnd(oth[j][:n])
    return LG
def qrow(it, LG): return dict(kind='q', set=it['set'], id=it['id'], video=it['video'], other=it['other'], stem=it.get('stem', it['video']), task=it['task'], gt=int(it['gt']), n_opt=int(it['n_opt']), segs=[int(a) for a in it['segs']],
                              segs_other=[int(a) for a in it['segs_other']], n_ev=int(it['n_ev']), nT=int(it['nT']), is_target=int(it.get('is_target', 1)), lg=LG)
@torch.no_grad()
def cap_eval(tag, proj):
    fo = f'{R18}/eval/{tag}_cap.json'
    if os.path.exists(fo): return
    t0 = time.time(); ST_ = [o for o in load_streams() if os.path.exists(f"{TD4}/{o['stream']}.npz")]; VA = []
    for o in ST_:
        if o['split'] != 'val': continue
        z = np.load(f"{TD4}/{o['stream']}.npz"); W = z['tile'].astype(np.float32)
        for t in range(len(W)):
            tg = target_ids(o, [t])
            if len(tg) > 8: VA.append((o['stream'], t, W[t], tg))
    random.Random(0).shuffle(VA); VA = VA[:400]; zf = np.load(f'{B}/results/r104/warm/val_final.npz'); same = all(VA[j][0] == str(zf['sid'][j]) and VA[j][1] == int(zf['t'][j]) for j in range(len(VA)))
    own, oth = [], []
    for j in range(len(VA)):
        s, t, w, tg = VA[j]; k = (j + 1) % len(VA)
        while VA[k][0] == s: k = (k + 1) % len(VA)
        so = proj(torch.from_numpy(w)[None].to(DEV))[0]; sx = proj(torch.from_numpy(VA[k][2])[None].to(DEV))[0]
        reset(c0); own.append(float(desc_ce(c0, QMP + GWS, tg, write1(so, 0, True), {}))); reset(c0); oth.append(float(desc_ce(c0, QMP + GWS, tg, write1(sx, 0, True), {})))
    own, oth = np.array(own), np.array(oth); reset(c0)
    r = dict(tag=tag, n=len(own), ce_own=float(own.mean()), ce_other=float(oth.mean()), own_lt_other=int((own < oth).sum()), ref_own=float(zf['own'].mean()), ref_other=float(zf['oth'].mean()), ref_none=float(zf['non'].mean()),
             ref_own_lt_other=int((zf['own'] < zf['oth']).sum()), same_items_as_r104=bool(same), maxabs_own_vs_ref=float(np.abs(own - zf['own']).max()), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB)
    np.savez(f'{R18}/eval/{tag}_cap.npz', own=own, oth=oth); json.dump(r, open(fo, 'w')); print('CAP', json.dumps(r), flush=True)
def full_eval(tag, proj, sets):
    proj.eval()
    for S_ in sets:
        if S_ == 'cap': cap_eval(tag, proj); continue
        fo = f'{R18}/eval/{tag}_{S_}.jsonl'
        if os.path.exists(fo): continue
        items = LVBI if S_ == 'lvb' else VALI; t0 = time.time(); out = []
        for it in items:
            out.append(qrow(it, eval_single(it, proj)))
            if len(out) % 50 == 0: print('Q', tag, S_, len(out), round(time.time() - t0, 1), flush=True)
        with open(fo + '.tmp', 'w') as f:
            for r in out: f.write(json.dumps(r) + '\n')
            f.write(json.dumps(dict(kind='meta', tag=tag, set=S_, n=len(out), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, maxseg=A.maxseg, truncated=sum(int(it['n_ev'] > A.maxseg) for it in items))) + '\n')
        os.replace(fo + '.tmp', fo); print('EVAL', tag, S_, len(out), round(time.time() - t0, 1), flush=True)
NONE0 = {}
def validate(step, proj, OUTD, items=None):
    was = proj.training; proj.eval(); items = items or VALI; t0 = time.time(); c = dict(own=0, other=0, none=0)
    for it in items:
        lg = eval_single(it, proj, allk=False, none=it['id'] not in NONE0)
        if it['id'] not in NONE0: NONE0[it['id']] = int(int(np.argmax(lg['none@o0'])) == it['gt'])
        c['none'] += NONE0[it['id']]
        for w in ('own', 'other'): c[w] += int(int(np.argmax(lg[f'{w}@o0'])) == it['gt'])
    proj.train(was); r = dict(step=step, n=len(items), **c, sec=round(time.time() - t0, 1), job=JOB); print('VAL', json.dumps(r), flush=True)
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
    return r
# ---------------- training
FWD = fwd_single if A.fwd == 'single' else fwd
def gnorm(ps): return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) + 0.0)) if any(p.grad is not None for p in ps) else 0.0
def train(arm, nsteps, OUTD, TR, STW, smoke=False):
    os.makedirs(OUTD, exist_ok=True); proj = copy.deepcopy(PROJ['P1']); lora_reinit(); PL = arm == 'PL'
    for p in proj.parameters(): p.requires_grad_(PL)
    proj.train(PL); LP = LZ.params(); LA = [m.A for m in LZ.LORA['mods'].values()]; LB = [m.B for m in LZ.LORA['mods'].values()]; PP = list(proj.parameters())
    opt = torch.optim.AdamW(([dict(params=PP, lr=A.lr_proj, weight_decay=0.01)] if PL else []) + [dict(params=LP, lr=A.lr_lora, weight_decay=0.01)])
    cosf = lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, A.steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, ([lambda s: min(1.0, (s + 1) / 20) * cosf(s)] if PL else []) + [lambda s: min(1.0, (s + 1) / 10) * cosf(s)])
    order = make_order(len(TR), A.steps, A.bs, A.seed); SP = f'{OUTD}/state.pt'; start = 0
    def ck(step): return dict(arm=arm, step=step, lora=LZ.state(), VIS_RMS=float(proj.scale), **(dict(proj={k: v.detach().float().cpu() for k, v in proj.state_dict().items()}) if PL else {}))
    if os.path.exists(SP) and not smoke:
        st = torch.load(SP, map_location='cpu', weights_only=False); LZ.load(st['lora']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']
        if PL: proj.load_state_dict(st['proj'])
        print('RESUMED at step', start, flush=True)
    if start == 0 and not smoke: validate(0, proj, OUTD); torch.save(ck(0), f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); rows = batch(step, TR, STW, order, A.bs); m = dict(ce=0.0, kl=0.0, own=0, other=0, none=0)
        for idx, own, oth, non in FWD('val', rows, proj):
            l = 0.0
            for j, r in enumerate(idx):
                n, gt = rows[r]['n'], rows[r]['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1)
                ce = -lo[gt]; kl = (ln_.exp() * (ln_ - lx)).sum(); l = l + ce + A.wkl * kl
                m['ce'] += float(ce); m['kl'] += float(kl); m['own'] += int(int(lo.argmax()) == gt); m['other'] += int(int(lx.argmax()) == gt); m['none'] += int(int(ln_.argmax()) == gt)
            (l / len(rows)).backward()
        g = dict(gA=gnorm(LA), gB=gnorm(LB), gP=gnorm(PP)); torch.nn.utils.clip_grad_norm_((PP if PL else []) + LP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, fwd=A.fwd, ce=round(m['ce'] / A.bs, 4), kl=round(m['kl'] / A.bs, 5), own=m['own'], other=m['other'], none=m['none'], **{k: round(v, 4) for k, v in g.items()}, lr=[round(x, 7) for x in sched.get_last_lr()],
                 sec=round(time.time() - t1, 2), nseg=sum(len(R['Wo']) for R in rows), job=JOB, gpu=GPU)
        acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm=arm, step=step + 1, ce=round(np.mean([x['ce'] for x in w]), 4), kl=round(np.mean([x['kl'] for x in w]), 5), acc_own=round(sum(x['own'] for x in w) / (len(w) * A.bs), 3),
                  acc_other=round(sum(x['other'] for x in w) / (len(w) * A.bs), 3), acc_qonly=round(sum(x['none'] for x in w) / (len(w) * A.bs), 3), gA=r['gA'], gB=r['gB'], gP=r['gP'], lr=r['lr'], sec_step=round(np.mean([x['sec'] for x in w]), 2),
                  el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % A.val_every == 0 and not smoke:
            validate(step + 1, proj, OUTD); torch.save(ck(step + 1), f'{OUTD}/val_step{step + 1}.pt')
            torch.save(dict(ck(step + 1), opt=opt.state_dict(), sched=sched.state_dict()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    return proj
def load_ck(path):
    proj = copy.deepcopy(PROJ['P1']); lora_reinit()
    if path and path != 'step0':
        st = torch.load(f'{B}/{path}', map_location='cpu', weights_only=False); print('ckpt', path, 'step', st['step'], 'lora tensors', LZ.load(st['lora']), 'proj' in st, flush=True)
        if 'proj' in st: proj.load_state_dict(st['proj'])
    return proj.eval()
SETS = [s for s in A.sets.split(',') if s]
if A.mode == 'eval': full_eval(A.tag, load_ck(A.ckpt), SETS)
elif A.mode == 'train':
    TR, STW, info = train_items(); print('DATA', json.dumps(info), 'val', len(VALI), 'lvb', len(LVBI), 'gpu', GPU, flush=True); json.dump(info, open(f'{R18}/data_info.json', 'w'))
    if A.eval0: full_eval('step0', load_ck('step0'), SETS)
    NAME = A.name or A.arm; proj = train(A.arm, A.steps, f'{R18}/{NAME}', TR, STW); torch.save(dict(arm=A.arm, step=A.steps, lora=LZ.state(), VIS_RMS=float(proj.scale), **(dict(proj={k: v.detach().float().cpu() for k, v in proj.state_dict().items()}) if A.arm == 'PL' else {})), f'{R18}/{NAME}/final.pt')
    full_eval(f'{NAME}_final', proj, SETS)
elif A.mode == 'smoke':
    CH = dict(gpu=GPU, job=JOB); TR, STW, info = train_items(); CH['data'] = info; print('DATA', json.dumps(info), 'val', len(VALI), 'lvb', len(LVBI), flush=True)
    P1 = PROJ['P1'].eval(); CH['loraB_absmax_after_reinit'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    # (1) step 0 (frozen projector, LoRA B = 0, LoRA switched on in the writes) vs m117's own run_q (P1, LoRA off)
    its = LVBI[::32][:10] + VALI[::21][:10]; t1 = time.time(); ref = [run_q(it, True) for it in its]; tr = time.time() - t1; t1 = time.time(); mine = eval_items(its[:10], P1) + eval_items(its[10:], P1); tm = time.time() - t1
    mx = 0.0; fl = 0; nr = 0
    for a, b in zip(ref, mine):
        for k in b:
            ka = k if k.startswith('none') else 'P1:' + k; nr += 1; mx = max(mx, max(abs(p - q) for p, q in zip(a[ka], b[k]))); fl += int(np.argmax(a[ka]) != np.argmax(b[k]))
    CH['step0_vs_m117'] = dict(questions=len(its), reads=nr, max_letter_diff=mx, choice_differs=fl, sec_m117=round(tr, 1), sec_m118=round(tm, 1)); print('CHECK1', json.dumps(CH['step0_vs_m117']), flush=True)
    # (2) gradient-mode batched read vs no-grad read on one training batch (step 0)
    order = make_order(len(TR), A.steps, A.bs, A.seed); rows = batch(0, TR, STW, order, A.bs); d = 0.0; fl = 0
    with torch.no_grad(): a = {tuple(idx): (own.clone(), oth.clone()) for idx, own, oth, non in fwd('val', rows, P1)}
    for idx, own, oth, non in fwd('val', rows, P1):
        for w in (0, 1):
            y = (own, oth)[w].detach(); x = a[tuple(idx)][w]; d = max(d, float((x - y).abs().max())); fl += int((x[:, :4].argmax(-1) != y[:, :4].argmax(-1)).sum())
    CH['grad_vs_nograd'] = dict(rows=2 * len(rows), max_letter_diff=d, choice_differs=fl, requires_grad=bool(own.requires_grad)); print('CHECK2', json.dumps(CH['grad_vs_nograd']), flush=True)
    # (3) a few updates per arm: gradients, timing, memory; (4) validation and evaluation timing
    for arm in ('L', 'PL'):
        t1 = time.time(); pj = train(arm, 6, f'{R18}/smoke_{arm}', TR, STW, smoke=True); CH[f'sec_6steps_{arm}'] = round(time.time() - t1, 1); CH[f'loraB_absmax_{arm}'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
        CH[f'proj_moved_{arm}'] = float(max((p.detach() - q.detach()).abs().max() for p, q in zip(pj.parameters(), PROJ['P1'].parameters())))
        CH[f'val20_{arm}'] = validate(6, pj, None, VALI[:20]); CH[f'gb_{arm}'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    t1 = time.time(); eval_items(LVBI[:16][:8], pj); eval_items(LVBI[8:16], pj); CH['sec_eval_16_lvb_all_orders'] = round(time.time() - t1, 1)
    t1 = time.time(); validate(0, P1, None); CH['sec_val209'] = round(time.time() - t1, 1)
    json.dump(CH, open(f'{R18}/smoke_checks.json', 'w'), indent=1); print('SMOKE', json.dumps(CH), flush=True)
print('ALL_DONE', flush=True)

if A.mode == 'diag':
    # Why does step 0 differ from m117's run_q? Separate (a) batch composition / padding numerics from (b) a wiring error in fwd.
    P1 = PROJ['P1'].eval(); its = LVBI[::32][:10] + VALI[::21][:10]; D = {}
    def cmp(a, b, pa='P1:', pb=''):
        o = {}
        for w in ('none', 'own', 'other'):
            mx = 0.0; fl = 0; nr = 0; bit = 0
            for x, y in zip(a, b):
                for k in range(8):
                    ka = (f'none@o{k}' if w == 'none' else f'{pa}{w}@o{k}'); kb = (f'none@o{k}' if w == 'none' else f'{pb}{w}@o{k}')
                    if ka not in x or kb not in y: continue
                    nr += 1; mx = max(mx, max(abs(p - q) for p, q in zip(x[ka], y[kb]))); fl += int(np.argmax(x[ka]) != np.argmax(y[kb])); bit += int(x[ka] == y[kb])
            o[w] = dict(reads=nr, max_diff=mx, choice_differs=fl, identical=bit)
        return o
    refB = [run_q(it, True) for it in its]; refS = [run_q(it, False) for it in its]; refB2 = [run_q(it, True) for it in its]
    m1 = [eval_items([it], P1)[0] for it in its]; m8 = eval_items(its[:10], P1) + eval_items(its[10:], P1); m1b = [eval_items([it], P1)[0] for it in its]
    D['m117_batched_vs_m117_batched_again'] = cmp(refB, refB2, 'P1:', 'P1:'); D['m117_batched_vs_m117_one_by_one'] = cmp(refB, refS, 'P1:', 'P1:')
    D['m117_batched_vs_m118_one_question_per_call'] = cmp(refB, m1); D['m117_batched_vs_m118_8_questions_per_call'] = cmp(refB, m8); D['m118_1q_vs_m118_1q_again'] = cmp(m1, m1b, '', ''); D['m117_one_by_one_vs_m118_8q'] = cmp(refS, m8)
    # wiring: K/V sections built inside a mixed 8-question call vs m117's own per-question writeB + seq_of
    with torch.no_grad():
        rel = []; sep = []; wrong = 0
        for grp in (its[:10], its[10:]):
            by = {}
            for u, it in enumerate(grp): by.setdefault(len(it['Wo']), []).append(u)
            for ns, us in by.items():
                U = len(us); Wc = np.concatenate([grp[u]['Wo'] for u in us] + [grp[u]['Wx'] for u in us]).astype(np.float32); K = writeX(P1(torch.from_numpy(Wc).to(DEV)), list(range(ns)) * (2 * U), True)
                sec = {li: tuple(T.view(2 * U, ns, T.shape[1], GWS, T.shape[-1]).permute(0, 2, 1, 3, 4).reshape(2 * U, T.shape[1], GWS * ns, T.shape[-1]).float() for T in K[li]) for li in FULL}
                for j, u in enumerate(us):
                    it = grp[u]; so, sx = P1(torch.from_numpy(it['Wo']).to(DEV)), P1(torch.from_numpy(it['Wx']).to(DEV)); Kr = writeB(torch.cat([so, sx]), list(range(ns)) * 2, False); Eo, Ex = seq_of(Kr, list(range(ns))), seq_of(Kr, list(range(ns, 2 * ns)))
                    for li in FULL:
                        for w in (0, 1):
                            a = Eo[li][w][0].float(); b = Ex[li][w][0].float(); mo = sec[li][w][j]; mx_ = sec[li][w][U + j]
                            d_own = float((mo - a).norm() / a.norm()); d_oth = float((mx_ - b).norm() / b.norm()); d_sep = float((a - b).norm() / a.norm()); rel += [d_own, d_oth]; sep.append(d_sep); wrong += int(float((mo - b).norm()) < float((mo - a).norm()))
        D['kv_sections_vs_m117_write'] = dict(n=len(rel), rel_diff_max=max(rel), rel_diff_mean=float(np.mean(rel)), own_vs_other_rel_dist_mean=float(np.mean(sep)), own_vs_other_rel_dist_min=min(sep), closer_to_other_than_own=wrong)
    # padding alone: one question's 4 orders read alone vs the same rows right-padded by 60 extra tokens (question only)
    with torch.no_grad():
        pd = 0.0
        for it in its:
            idl = [ids_of(it['set'], it['x'], k) for k in range(it['n_opt'])]; a = readX(it['set'], idl, QMP); b = readX(it['set'], idl + [idl[0] + [idl[0][-1]] * 60], QMP)[:len(idl)]; pd = max(pd, float((a - b).abs().max()))
        D['question_only_same_rows_plus_one_longer_row'] = pd
    json.dump(D, open(f'{R18}/diag_checks.json', 'w'), indent=1); print('DIAG', json.dumps(D), flush=True)
print('ALL_DONE2', flush=True)

if A.mode == 'gcheck':
    # batched training forward vs per-sample reference forward: same loss gradient? plus per-question evaluation identity with m117.
    TR, STW, info = train_items(); order = make_order(len(TR), A.steps, A.bs, A.seed); G = dict(gpu=GPU, job=JOB)
    its = LVBI[::64][:4] + VALI[::42][:4]; P1 = PROJ['P1'].eval(); lora_reinit(); mx = 0.0; nr = 0; t1 = time.time()
    for it in its:
        a = run_q(it, False); b = eval_single(it, P1)
        for k in b: nr += 1; mx = max(mx, max(abs(p - q) for p, q in zip(a[k if k.startswith('none') else 'P1:' + k], b[k])))
    G['eval_single_vs_m117_one_by_one'] = dict(questions=len(its), reads=nr, max_letter_diff=mx, sec_per_question=round((time.time() - t1) / len(its) / 2, 2)); print('G1', json.dumps(G), flush=True)
    def grads(F, rows, proj, LB, LAp, PP):
        for p in LB + LAp + PP: p.grad = None
        t1 = time.time(); S_ = {}; L_ = 0.0
        for idx, own, oth, non in F('val', rows, proj):
            l = 0.0
            for j, r in enumerate(idx):
                n, gt = rows[r]['n'], rows[r]['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1)
                l = l + (-lo[gt]) + A.wkl * (ln_.exp() * (ln_ - lx)).sum(); S_[r] = (own[j, :n].detach().float().cpu(), oth[j, :n].detach().float().cpu())
            (l / len(rows)).backward(); L_ += float(l) / len(rows)
        fl = lambda ps: torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().float().flatten().cpu() for p in ps])
        return fl(LB), fl(LAp), fl(PP), S_, L_, time.time() - t1
    cs = lambda a, b: float((a * b).sum() / (a.norm() * b.norm() + 1e-30))
    for name, warm in (('step0', 0), ('after_30_batched_updates', 30)):
        proj = copy.deepcopy(PROJ['P1']); lora_reinit(); LAp = [m.A for m in LZ.LORA['mods'].values()]; LB = [m.B for m in LZ.LORA['mods'].values()]; PP = list(proj.parameters())
        for p in PP: p.requires_grad_(True)
        if warm:
            proj.train(); opt = torch.optim.AdamW([dict(params=PP, lr=A.lr_proj, weight_decay=0.01), dict(params=LZ.params(), lr=A.lr_lora, weight_decay=0.01)])
            for s in range(warm):
                for idx, own, oth, non in fwd('val', batch(s, TR, STW, order, A.bs), proj):
                    l = 0.0
                    for j, r in enumerate(idx):
                        R = batch(s, TR, STW, order, A.bs)[r]; n, gt = R['n'], R['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1); l = l + (-lo[gt]) + A.wkl * (ln_.exp() * (ln_ - lx)).sum()
                    (l / A.bs).backward()
                torch.nn.utils.clip_grad_norm_(PP + LZ.params(), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        proj.eval(); rows = batch(500, TR, STW, order, A.bs)
        b1, a1, p1, s1, l1, t1 = grads(fwd, rows, proj, LB, LAp, PP); b2, a2, p2, s2, l2, t2 = grads(fwd_single, rows, proj, LB, LAp, PP); b3, a3, p3, s3, l3, t3 = grads(fwd_single, batch(501, TR, STW, order, A.bs), proj, LB, LAp, PP)
        d = max(float((s1[r][w] - s2[r][w]).abs().max()) for r in s1 for w in (0, 1)); fl = sum(int(s1[r][w].argmax() != s2[r][w].argmax()) for r in s1 for w in (0, 1))
        # per-sample grad-mode read vs the no-grad per-question reference read (same weights, same rows)
        dr = 0.0; flr = 0
        with torch.no_grad():
            for r, R in enumerate(rows):
                ns = len(R['Wo']); so = proj(torch.from_numpy(R['Wo']).to(DEV)); Eo = catw([write1(so[j], j, True) for j in range(ns)]); reset(c0); ref = qa_read(c0, QMP + GWS * ns, R['q'], Eo, {})[1].float().cpu()
                dr = max(dr, float((ref - s2[r][0]).abs().max())); flr += int(ref.argmax() != s2[r][0].argmax())
        reset(c0)
        G[name] = dict(loss_batched=round(l1, 4), loss_single=round(l2, 4), cos_loraB=cs(b1, b2), cos_loraA=cs(a1, a2), cos_proj=cs(p1, p2), norm_ratio_loraB=float(b1.norm() / (b2.norm() + 1e-30)), norm_ratio_proj=float(p1.norm() / (p2.norm() + 1e-30)),
                       cos_between_two_different_batches_loraB=cs(b2, b3), cos_between_two_different_batches_proj=cs(p2, p3), scores_batched_vs_single_maxdiff=d, scores_batched_vs_single_choice_differs=fl, reads=2 * len(rows),
                       single_grad_read_vs_nograd_reference_maxdiff=dr, single_grad_read_vs_nograd_reference_choice_differs=flr, sec_batched_step=round(t1, 2), sec_single_step=round(t2, 2))
        print('G2', name, json.dumps(G[name]), flush=True)
    json.dump(G, open(f'{R18}/gcheck.json', 'w'), indent=1); print('GCHECK', json.dumps(G), flush=True)
print('ALL_DONE3', flush=True)
