"""ovo-116 (2026-11-14, user-approved; frozen first test sha 1558742171fb): two-arm training with the projector frozen at ovo-104's caption-
aligned final weights (results/r104/warm/final.pt, requires_grad False, eval mode = no dropout). Everything else = the first 50 updates of
ovo-111 (m111t.py): the same 200 stream pairs in the same order (random.Random(111) shuffle), the same per-stream budget / condition draw
(plan_of), the same losses (QA cross-entropy + letter-normalised own/other contrast on blind-test-needs-video questions, 1:1), the same learning-
rate schedule (10-step warm-up + cosine over all 200 pairs, not rescaled), stopped after update 50 (--stop_at).
 arm A: only the 48 gates (lr 1e-2, no weight decay); the LoRA modules stay installed with B = 0 and no gradient (bitwise = no LoRA).
 arm B: gates + segment key/value LoRA (rank 16, alpha 16, A from seed 110 as ovo-110/111, B = 0 start, lr 1e-4, weight decay 0.01).
Both arms are trained in the same job on the same in-memory stream states, update by update (arm A then arm B); the streams are computed live
from the decoded videos (no pre-run files). One AdamW + LambdaLR per arm; clipping 1.0 over the arm's trained parameters.
Checkpoints <out>/arm{A,B}/val_step{0,25,50}.pt (projector bf16 = final.pt exactly + VIS_RMS + LoRA + gate; arm A's LoRA has B = 0).
state.pt (both arms) after every update for resume; a lock with heartbeat keeps a twin from running (as m111t.py).
Modes: train | smoke (checks 1-3) | repro (check 4: projector = ovo-107 val_step200, trainable, ovo-111's three parameter groups; first
update's losses and gradient norms vs ovo-111's log, no optimiser step)."""
import os, sys, json, time, math, random, argparse, hashlib, threading
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='train'); ap.add_argument('--init', default='results/r104/warm/final.pt'); ap.add_argument('--out', default='results/r116/train')
ap.add_argument('--repro_init', default='results/r107/train_qw/val_step200.pt')
ap.add_argument('--train', default='data/vmt/streams_train_askall.json,data/vmt/streams_train_extra.json'); ap.add_argument('--val', default='data/vmt/streams_val2.json'); ap.add_argument('--pick', default='results/r111/val_pick.json')
ap.add_argument('--buds', default='2048,4096,8192'); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--gate_lr', type=float, default=1e-2); ap.add_argument('--wc', type=float, default=1.0)
ap.add_argument('--val_every', type=int, default=25); ap.add_argument('--stop_at', type=int, default=50); ap.add_argument('--seed', type=int, default=111); ap.add_argument('--dn', default='auto'); ap.add_argument('--max_min', type=float, default=1e9)
ap.add_argument('--pad', type=float, default=1.0); ap.add_argument('--wait_lock', type=float, default=0); ap.add_argument('--smoke_val', default='v_UyqM2sglj1s')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m104lib as _m4, m110lora as LZ, m111g as MG
LORAP = LZ.install(lm, FULL, 16, 16.0); LZ.patch_writes(_m6); GP = MG.GATE['g']
AV = f'{B}/data/vmt/all'; os.makedirs(f'{AV}/v2', exist_ok=True); _m4.VD = AV
GPU = torch.cuda.get_device_name(0)
if args.dn == 'auto': args.dn = 'torch' if 'H100' in GPU else 'fla'
OUT = f'{B}/{args.out}'; VC = f'{B}/results/r111/valcache'; os.makedirs(OUT, exist_ok=True); random.seed(args.seed); torch.manual_seed(args.seed)
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
seed_of = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:6], 16)
proj = load_proj100(f'{B}/{args.repro_init if args.mode == "repro" else args.init}')
FLAG = dict(writes_grad=True, proj_grad=args.mode == 'repro')
def link(pc):
    dst = f"{AV}/v2/{pc['stem']}.mp4"
    if not os.path.exists(dst): os.symlink(f"{B}/data/vript/v2/{pc['stem']}.mp4" if pc['source'] == 'Panda-70M' else f"{B}/data/vmt/v2/{pc['stem']}.mp4", dst)
def tiles(pc): z = np.load(f"{B}/results/r106/tiles/{pc['stem']}.npz" if pc['source'] == 'Panda-70M' else f"{B}/results/r111/tiles/{pc['stem']}.npz"); return z['tile'].astype(np.float32)[:pc['nseg']]
def W_of(s): return torch.from_numpy(np.concatenate([tiles(pc) for pc in s['pieces']])).to(DEV)
def by_prop(Wp, nT): return Wp[torch.clamp((torch.arange(nT, device=DEV).float() * len(Wp) / nT).floor().long(), max=len(Wp) - 1)]
def mcq(x, k=0): n = len(x['options']); return dict(fmt='mc', question=x['question'], options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
rnd = lambda t: [round(float(a), 4) for a in t]
def decode_comp(s):
    for pc in s['pieces']: link(pc)
    return decode_vript(dict(nC=s['nC'], segs=[dict(video=pc['stem'], la=pc['la'], lb=pc['lb']) for pc in s['pieces']]))
@torch.no_grad()
def stream_comp(s, pairs, bud):
    """one stream of a composed sequence at detail budget bud (section carved from it); CPU snapshot at every segment end; blind test at the
    question position; full end cache; kept detail-store token positions per layer and KV head (for the evidence deletion)."""
    tp = time.time(); Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == s['nC'], (nC, s['nC']); P = S['P']; mp = maxpos(S, nC - 1); tp = time.time() - tp
    starts = torch.tensor([sp[0] for sp in S['spans']], device=DEV)
    t0 = time.time(); VCc = vision_all(S); tv = time.time() - t0; kends = s['kends']; nT = len(kends); SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    SNAP, TPOS = {}, {}
    def hook(k, cache):
        if k not in SIDE_AT: return
        sn = dict(kv={li: (cache.layers[li].keys.to('cpu', copy=True), cache.layers[li].values.to('cpu', copy=True)) for li in FULL},
                  lin={i: (r.to('cpu', copy=True), cv.to('cpu', copy=True)) for i, (r, cv) in lin_states(cache).items()})
        for t in SIDE_AT[k]: SNAP[t] = sn; TPOS[t] = maxpos(S, k) + 1
    nsched = [min(bud, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    tb = time.time(); c0 = fwd(S, 0, P, None); C0 = dict(kv={li: (c0.layers[li].keys.clone(), c0.layers[li].values.clone()) for li in FULL}, lin={i: (r.clone(), cv.clone()) for i, (r, cv) in lin_states(c0).items()})
    BL, QO = {}, {}
    for q in s['qs']:
        if q['fmt'] != 'mc': continue
        rr = []
        for k in range(3):
            q2 = mcq(QF[q['id']], k); sc = qa_read(c0, mp, q2)[1]; rr.append(int(int(sc.argmax()) == q2['gt']))
            if k == 0: QO[q['id']] = rnd(sc)
        BL[q['id']] = dict(right_each=rr, blind=int(sum(rr) >= 2))
    del c0; tb = time.time() - tb
    t0 = time.time(); cache, lay, st = MG.stream100b(S, seed_of(s['target']), VCc, nsched, nsec, hook=hook); ts = time.time() - t0; del VCc, S
    assert len(groups_for(nT)) == nT, 'section merged'
    return dict(P=P, mp=mp, cache=cache, lay=lay, starts=starts, SNAP=SNAP, TPOS=TPOS, nT=nT, C0=C0, BL=BL, QO=QO, bud=bud, s=s,
                info=dict(G=nT, section_entries=nT * GWS, sec_prep=round(tp, 1), sec_vision=round(tv, 1), sec_blind=round(tb, 1), sec_stream=round(ts, 1), over_budget=st['over_base_max'], per_layer=[dict(layer=li, prefix=lay[j]['P'], detail_store=lay[j]['old'], recent=lay[j]['rec']) for j, li in enumerate(FULL)]))
def hm_of(R1, q): a, b = MG.ev_window(R1['s'], q, QF, args.pad); return MG.make_hm(R1['cache'], R1['lay'], R1['starts'], a, b)
def load_ck(path):
    ck = torch.load(path, map_location='cpu', weights_only=False); lsd = {k: ck.pop(k) for k in list(ck) if k.startswith('lora.')}; gsd = {k: ck.pop(k) for k in list(ck) if k.startswith('gate.')}; ck.pop('VIS_RMS', None)
    proj.load_state_dict({k: v.float() for k, v in ck.items()}); return LZ.load(lsd), MG.gate_load(gsd)
def wsave(path): torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale), **LZ.state(), **MG.gate_state()), path)
def gates(): return [[round(float(x), 5) for x in row] for row in GP.detach().cpu()]
# ---------------- reads (validation, smoke)
@torch.no_grad()
def reads(R1, Wown, Wx, LG, conds=('keep', 'del'), DEL=None):
    """per question: none / own / other under each condition -> LG[id][<cond prefix><read>_<bud>]."""
    bud = R1['bud']; s = R1['s']; tr = proj.training; proj.eval(); so, sx = proj(Wown), proj(Wx); Ko, Vo, G = section_of(R1, so); Kx, Vx, _ = section_of(R1, sx); SEC = {'own': sec_mean(Ko, Vo, G), 'other': sec_mean(Kx, Vx, G)}
    qs = [q for q in s['qs'] if q['fmt'] == 'mc']; cache = R1['cache']
    for cond in conds:
        if cond == 'mask': full = {li: (cache.layers[li].keys, cache.layers[li].values) for li in FULL}; set_kv(cache, masked_kv(cache, R1['lay']))
        pre = {'keep': '', 'del': 'del_', 'mask': 'masked_'}[cond]
        for q in qs:
            x = mcq(QF[q['id']]); hm = None
            if cond == 'del':
                hm, nd = hm_of(R1, q)
                if DEL is not None: DEL[q['id']][str(bud)] = dict(masked_per_layer=nd, masked_total_mean_heads=round(sum(nd), 1))
            with MG.deletion(hm):
                LG[q['id']][f'{pre}none_{bud}'] = rnd(qa_read(cache, R1['mp'], x)[1])
                for k in SEC: LG[q['id']][f'{pre}{k}_{bud}'] = rnd(qa_read(cache, R1['mp'], x, *SEC[k])[1])
        if cond == 'mask': set_kv(cache, full)
    if tr: proj.train()
def rows_of(s, R1, LG, info, extra, DEL=None):
    qs = [q for q in s['qs'] if q['fmt'] == 'mc']
    rows = [dict(kind='q', id=q['id'], target=s['target'], stem=q.get('stem', s['target']), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], whole=QF[q['id']]['whole'], dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'],
                 **R1['BL'][q['id']], lg=dict(LG[q['id']], qonly=R1['QO'][q['id']]), deleted=(DEL or {}).get(q['id'])) for q in qs]
    return rows + [dict(kind='stream', target=s['target'], partner=s['partner'], nC=s['nC'], nT=s['nT'], t_q=s['t_q'], pieces=len(s['pieces']), info=info, gpu=GPU, **extra)]
def save_vc(R1, path):
    c = R1['cache']; d = {k: R1[k] for k in ('SNAP', 'TPOS', 'nT', 'mp', 'P', 'C0', 'BL', 'QO', 'bud', 'info')}
    d['lay'] = [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in L_.items()} for L_ in R1['lay']]; d['starts'] = R1['starts'].cpu()
    d['END'] = dict(kv={li: (c.layers[li].keys.cpu(), c.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(c).items()})
    torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)
def load_vc(path, s):
    d = torch.load(path, map_location='cpu', weights_only=False); d['cache'] = cache_from(d.pop('END')); d['s'] = s; d['starts'] = d['starts'].to(DEV)
    d['lay'] = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in L_.items()} for L_ in d['lay']]; return d
# ---------------- training update on one stream pair
def accum(RX, RY, ntot, out, cond):
    """gradients of stream X's questions under condition cond (own route = X's vectors, negative = partner Y's vectors in X's slots), / ntot."""
    nT = RX['nT']; soA = proj(RX['W']); sdA = soA.detach(); soB = proj(by_prop(RY['W'], nT)); sdB = soB.detach(); t0 = time.time()
    KA, VA_, G = section_of(RX, sdA); KB, VB_, _ = section_of(RX, sdB); tw = time.time() - t0
    RKA = {li: KA[li].requires_grad_(True) for li in FULL}; RVA = {li: VA_[li].requires_grad_(True) for li in FULL}; RKB = {li: KB[li].requires_grad_(True) for li in FULL}; RVB = {li: VB_[li].requires_grad_(True) for li in FULL}
    t0 = time.time(); nc = 0; cache = RX['cache']
    if cond == 'mask': full = {li: (cache.layers[li].keys, cache.layers[li].values) for li in FULL}; set_kv(cache, masked_kv(cache, RX['lay']))
    for q in RX['s']['qs']:
        if q['fmt'] != 'mc': continue
        x = mcq(QF[q['id']]); u_ = RX['BL'][q['id']]['blind'] == 0; hm = hm_of(RX, q)[0] if cond == 'del' else None
        with MG.deletion(hm):
            set_dn(args.dn); ce, sco = qa_read(cache, RX['mp'], x, *sec_mean(RKA, RVA, G))
            if u_:
                _, scx = qa_read(cache, RX['mp'], x, *sec_mean(RKB, RVB, G)); lco = Fn.softplus(scx.log_softmax(-1)[x['gt']] - sco.log_softmax(-1)[x['gt']]); nc += 1
                out['acc_own_nv'].append(int(int(sco.argmax()) == x['gt'])); out['acc_other_nv'].append(int(int(scx.argmax()) == x['gt'])); out['lc_nv'].append(float(lco))
            else: lco = torch.zeros((), device=DEV)
            ((ce + args.wc * lco) / ntot).backward(); set_dn('fla')
        out['lq'].append(float(ce)); out['acc_own'].append(int(int(sco.argmax()) == x['gt'])); out['cond'].append(cond)
    if cond == 'mask': set_kv(cache, full)
    tr = time.time() - t0; t0 = time.time(); set_dn(args.dn)
    if FLAG['writes_grad'] and RKA[FULL[0]].grad is not None:   # ovo-116: write gradients only when the LoRA (or, in repro mode, the projector) is trained
        slA = sdA.clone().requires_grad_(True); recompute_writes(RX, slA, RKA, RVA)
        if FLAG['proj_grad']: soA.backward(slA.grad)
    if FLAG['writes_grad'] and nc and RKB[FULL[0]].grad is not None:
        slB = sdB.clone().requires_grad_(True); recompute_writes(RX, slB, RKB, RVB)
        if FLAG['proj_grad']: soB.backward(slB.grad)
    set_dn('fla'); out['sec_writes'] += tw; out['sec_reads'] += tr; out['sec_recompute'] += time.time() - t0; out['n_contrast'] += nc
def nq_mc(s): return sum(q['fmt'] == 'mc' for q in s['qs'])
def run_stream(s, pairs, bud, cond):
    R1 = stream_comp(s, pairs, bud); R1['W'] = W_of(s); R1['cond'] = cond; return R1
# ---------------- data
PAIRS = []
for f in args.train.split(','):
    L_ = json.load(open(f'{B}/{f}')); by = {s['target']: s for s in L_}; seen = set()
    for s in L_:
        if s['target'] in seen: continue
        p_ = by[s['partner']]; seen |= {s['target'], p_['target']}; PAIRS.append((s, p_))
BUDS = [int(b) for b in args.buds.split(',')]
def plan_of(s, ep=0):
    r_ = random.Random(seed_of(s['target']) + 1000 * ep); bud = r_.choice(BUDS); u = r_.random(); return bud, ('del' if u < 0.5 else 'mask' if u < 0.75 else 'keep')

# ---------------- ovo-116: arms
def freeze_proj():
    for p_ in proj.parameters(): p_.requires_grad_(False)
    proj.eval()
NUPD = len(PAIRS); LAM = lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, NUPD)))))   # = ovo-111
ORDER = list(range(len(PAIRS))); random.Random(args.seed).shuffle(ORDER)
MODS = list(LZ.LORA['mods'].values())
GA = nn.Parameter(torch.zeros_like(GP)); GB = nn.Parameter(torch.zeros_like(GP)); BSAVE = {}
def use_arm(X):
    """put arm X's trainable state into the model: gate tensor; LoRA B = 0 and no grad for arm A, arm B's own LoRA with grad."""
    MG.GATE['g'] = GA if X == 'A' else GB
    if X == 'A':
        for m_ in MODS:
            if id(m_) not in BSAVE: BSAVE[id(m_)] = m_.B.data.clone()
            m_.B.data.zero_(); m_.A.requires_grad_(False); m_.B.requires_grad_(False)
        FLAG['writes_grad'] = False
    else:
        for m_ in MODS:
            if id(m_) in BSAVE: m_.B.data.copy_(BSAVE.pop(id(m_)))
            m_.A.requires_grad_(True); m_.B.requires_grad_(True)
        FLAG['writes_grad'] = True
def arm_params(X): return [GA] if X == 'A' else LORAP + [GB]
def make_opt(X):
    o = torch.optim.AdamW([dict(params=[GA], lr=args.gate_lr, weight_decay=0.0)] if X == 'A' else [dict(params=LORAP, lr=args.lr, weight_decay=0.01), dict(params=[GB], lr=args.gate_lr, weight_decay=0.0)], lr=args.lr)
    return o, torch.optim.lr_scheduler.LambdaLR(o, LAM)
def update_arm(X, RA, RB, opt_, sched_, step=True, keep=None):
    use_arm(X); out = dict(lq=[], lc_nv=[], acc_own=[], acc_own_nv=[], acc_other_nv=[], cond=[], sec_writes=0.0, sec_reads=0.0, sec_recompute=0.0, n_contrast=0); ntot = nq_mc(RA['s']) + nq_mc(RB['s'])
    accum(RA, RB, ntot, out, RA['cond']); accum(RB, RA, ntot, out, RB['cond'])
    PS = arm_params(X); nrm = lambda ps: float(torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in ps if p_.grad is not None))) if any(p_.grad is not None for p_ in ps) else 0.0
    gl, gg = nrm(LORAP), nrm([MG.GATE['g']])
    assert all(p_.grad is None for p_ in proj.parameters()), 'projector got a gradient'
    if X == 'A': assert all(m_.A.grad is None and m_.B.grad is None for m_ in MODS), 'arm A LoRA got a gradient'
    if keep is not None: keep['gate'] = MG.GATE['g'].grad.detach().clone(); keep['lq'] = list(out['lq']); keep['lc'] = list(out['lc_nv']); keep['lora'] = {i: (m_.A.grad.clone() if m_.A.grad is not None else None, m_.B.grad.clone() if m_.B.grad is not None else None) for i, m_ in enumerate(MODS)}
    gn = float(torch.nn.utils.clip_grad_norm_(PS, 1.0))
    if step: opt_.step(); sched_.step()
    opt_.zero_grad(set_to_none=True); m = lambda v: float(np.mean(v)) if v else None
    return dict(arm=X, nq=ntot, n_contrast=out['n_contrast'], loss_qa=m(out['lq']), loss_contrast_nv=m(out['lc_nv']), loss=float(np.sum(out['lq']) / ntot + args.wc * np.sum(out['lc_nv']) / ntot), acc_own=m(out['acc_own']),
                acc_own_nv=m(out['acc_own_nv']), acc_other_nv=m(out['acc_other_nv']), gn=gn, gn_lora=gl, gn_gate=gg, lora_B_norm=float(torch.sqrt(sum((mm.B.detach() ** 2).sum() for mm in MODS))),
                gate_absmax_per_layer=[round(float(v), 5) for v in MG.GATE['g'].detach().abs().max(1).values], gate_mean_per_layer=[round(float(v), 5) for v in MG.GATE['g'].detach().mean(1)], lr=sched_.get_last_lr(),
                sec=dict(writes=round(out['sec_writes'], 1), reads=round(out['sec_reads'], 1), recompute=round(out['sec_recompute'], 1)))
def wsave_arm(path, X):
    use_arm(X); os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale), **LZ.state(), **MG.gate_state()), path + '.tmp'); os.replace(path + '.tmp', path)
FINAL = torch.load(f'{B}/{args.init}', map_location='cpu', weights_only=False)
def proj_equal_final(): return all(torch.equal(v.detach().cpu(), FINAL[k].float()) for k, v in proj.state_dict().items()) and float(proj.scale) == float(FINAL['VIS_RMS'])

if args.mode == 'repro':
    # check 4: ovo-111's own setting (projector ovo-107 val_step200, trainable, dropout on, three parameter groups), first update, no step
    TRAINP = list(proj.parameters()) + LORAP + [GP]
    opt = torch.optim.AdamW([dict(params=list(proj.parameters()), lr=args.lr, weight_decay=0.01), dict(params=LORAP, lr=args.lr, weight_decay=0.01), dict(params=[GP], lr=args.gate_lr, weight_decay=0.0)], lr=args.lr)
    proj.train(); sa, sb = PAIRS[ORDER[0]]; (ba, ca), (bb, cb) = plan_of(sa), plan_of(sb)
    pa, pb = decode_comp(sa), decode_comp(sb); RA = run_stream(sa, pa, ba, ca); RB = run_stream(sb, pb, bb, cb); del pa, pb
    out = dict(lq=[], lc_nv=[], acc_own=[], acc_own_nv=[], acc_other_nv=[], cond=[], sec_writes=0.0, sec_reads=0.0, sec_recompute=0.0, n_contrast=0); ntot = nq_mc(sa) + nq_mc(sb)
    accum(RA, RB, ntot, out, ca); accum(RB, RA, ntot, out, cb)
    nrm = lambda ps: float(torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in ps if p_.grad is not None))) if any(p_.grad is not None for p_ in ps) else 0.0
    gl, gg = nrm(LORAP), nrm([GP]); gn = float(torch.nn.utils.clip_grad_norm_(TRAINP, 1.0))
    L0 = json.loads(open(f'{B}/results/r111/train/log.jsonl').readline())
    mine = dict(loss=float(np.sum(out['lq']) / ntot + args.wc * np.sum(out['lc_nv']) / ntot), loss_qa=float(np.mean(out['lq'])), loss_contrast_nv=float(np.mean(out['lc_nv'])) if out['lc_nv'] else None, gn=gn, gn_gate=gg, gn_lora=gl)
    CH = dict(gpu=GPU, ref_gpu=L0['gpu'], pair=[sa['target'], sb['target']], ref_pair=[L0['a'], L0['b']], mine=mine, ref={k: L0[k] for k in mine}, bitwise={k: mine[k] == L0[k] for k in mine}, absdiff={k: (abs(mine[k] - L0[k]) if mine[k] is not None and L0[k] is not None else None) for k in mine})
    CH['pass_loss'] = CH['pair'] == CH['ref_pair'] and all(CH['absdiff'][k] is not None and (CH['bitwise'][k] or (CH['gpu'] != CH['ref_gpu'] and CH['absdiff'][k] < 1e-2)) for k in ('loss', 'loss_qa', 'loss_contrast_nv'))
    print('CHECK', json.dumps(CH), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
freeze_proj()
if args.mode == 'smoke':
    CH = dict(gpu=GPU)
    # check 1: projector = load_proj100(final.pt) (the ovo-104/107 loading), bitwise outputs on the same WeMM vectors; parameters = final.pt
    VS = json.load(open(f'{B}/{args.val}')); BYV = {s['target']: s for s in VS}; s = BYV[args.smoke_val]; Wv = W_of(s)
    ref = load_proj100(f'{B}/{args.init}'); ref.eval()
    with torch.no_grad(): CH['c1_proj_outputs_bitwise'] = bool(torch.equal(proj(Wv), ref(Wv))); CH['c1_proj_equals_final'] = proj_equal_final()
    del ref
    # check 2a: g = 0 -> every section read equals the read without a section (arm A and arm B at B = 0), 2K kept / masked / deleted
    R1 = load_vc(f'{VC}/{s["target"]}_2048.pt', s); Wx = by_prop(W_of(BYV[s['partner']]), s['nT']); ok = {}
    for X in ('A', 'B'):
        use_arm(X); L1 = {q['id']: {} for q in s['qs'] if q['fmt'] == 'mc'}; reads(R1, Wv, Wx, L1, ('keep', 'mask', 'del'))
        ok[X] = sum(L1[i][f'{p}{k}_2048'] == L1[i][f'{p}none_2048'] for i in L1 for p in ('', 'masked_', 'del_') for k in ('own', 'other')); ok[X + '_of'] = 6 * len(L1)
    CH['c2a_g0_section_reads_equal_none'] = ok
    # check 2b: same random gates, arm B with B = 0 vs arm A: reads bitwise equal
    gG = torch.Generator().manual_seed(1152); gr = (torch.randn(GA.shape, generator=gG) * 0.1).to(DEV)
    with torch.no_grad(): GA.copy_(gr); GB.copy_(gr)
    LA = {q['id']: {} for q in s['qs'] if q['fmt'] == 'mc'}; LB = {i: {} for i in LA}; use_arm('A'); reads(R1, Wv, Wx, LA, ('keep', 'del')); use_arm('B'); reads(R1, Wv, Wx, LB, ('keep', 'del'))
    CH['c2b_armB_B0_equals_armA'] = f"{sum(LA[i] == LB[i] for i in LA)}/{len(LA)}"; CH['c2b_section_reads_changed_by_g'] = sum(LA[i]['own_2048'] != LA[i]['none_2048'] for i in LA)
    del R1; torch.cuda.empty_cache()
    # check 2c + 3: one real update per arm on the shortest training pair (live streams), random gates (so the LoRA gets a gradient)
    sa, sb = min(PAIRS, key=lambda p: p[0]['nT'] + p[1]['nT']); (ba, ca), (bb, cb) = plan_of(sa), plan_of(sb); RA = run_stream(sa, decode_comp(sa), ba, ca); RB = run_stream(sb, decode_comp(sb), bb, cb); CH['c3_pair'] = [sa['target'], sb['target'], ca, cb]
    oA, sA = make_opt('A'); oB, sB = make_opt('B'); kA, kB = {}, {}
    P0 = {k: v.detach().clone() for k, v in proj.state_dict().items()}; L0 = [(m_.A.detach().clone(), m_.B.detach().clone()) for m_ in MODS]; gA0, gB0 = GA.detach().clone(), GB.detach().clone()
    rA = update_arm('A', RA, RB, oA, sA, step=True, keep=kA); use_arm('B')
    CH['c3_armA_gate_changed'] = not torch.equal(GA.detach(), gA0); CH['c3_armA_lora_unchanged'] = all(torch.equal(m_.A, a) and torch.equal(m_.B, b) for m_, (a, b) in zip(MODS, L0)); CH['c3_armA_armB_gate_untouched'] = torch.equal(GB.detach(), gB0)
    CH['c3_armA_proj_unchanged'] = all(torch.equal(v, P0[k]) for k, v in proj.state_dict().items())
    # check 2c: arm B at B = 0 with the same gate values as arm A had before its step -> same gate gradient and losses, bitwise
    with torch.no_grad(): GB.copy_(gA0)
    rB = update_arm('B', RA, RB, oB, sB, step=True, keep=kB)
    CH['c2c_armB_B0_losses_equal_armA'] = kA['lq'] == kB['lq'] and kA['lc'] == kB['lc']; CH['c2c_armB_B0_gate_grad_equal_armA'] = bool(torch.equal(kA['gate'], kB['gate']))
    CH['c3_armB_gate_changed'] = not torch.equal(GB.detach(), gA0); CH['c3_armB_lora_B_changed'] = any(not torch.equal(m_.B, b) for m_, (a, b) in zip(MODS, L0)); CH['c3_armB_lora_grad_nonzero'] = any(v[1] is not None and float(v[1].abs().sum()) > 0 for v in kB['lora'].values())
    CH['c3_armB_proj_unchanged'] = all(torch.equal(v, P0[k]) for k, v in proj.state_dict().items()); CH['c3_proj_equals_final_after'] = proj_equal_final()
    CH['upd_A'] = {k: rA[k] for k in ('loss', 'gn', 'gn_gate', 'gn_lora')}; CH['upd_B'] = {k: rB[k] for k in ('loss', 'gn', 'gn_gate', 'gn_lora')}; CH['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    CH['pass'] = bool(CH['c1_proj_outputs_bitwise'] and CH['c1_proj_equals_final'] and ok['A'] == ok['A_of'] and ok['B'] == ok['B_of'] and CH['c2b_armB_B0_equals_armA'] == f'{len(LA)}/{len(LA)}' and CH['c2c_armB_B0_losses_equal_armA'] and CH['c2c_armB_B0_gate_grad_equal_armA']
                      and CH['c3_armA_gate_changed'] and CH['c3_armA_lora_unchanged'] and CH['c3_armA_proj_unchanged'] and CH['c3_armB_gate_changed'] and CH['c3_armB_lora_B_changed'] and CH['c3_armB_proj_unchanged'] and CH['c3_proj_equals_final_after'])
    print('CHECK', json.dumps(CH), flush=True); print('ALL_DONE', flush=True); sys.exit(0 if CH['pass'] else 3)
# ---------------- train (lock with heartbeat, as m111t.py)
LK = f'{OUT}/lock'; JOB = os.environ.get('SLURM_JOB_ID', 'local')
def _take():
    for _ in range(3):
        try:
            fd = os.open(LK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, JOB.encode()); os.close(fd); return True
        except FileExistsError:
            try: holder = open(LK).read().strip(); age = time.time() - os.path.getmtime(LK)
            except FileNotFoundError: continue
            if holder == JOB: os.utime(LK, None); return True
            if age < 180: print('LOCKED_BY_OTHER', holder, round(age), flush=True); return False
            try: os.rename(LK, f'{LK}.stale.{JOB}')
            except FileNotFoundError: pass
    return False
t_w = time.time()
while not _take():
    if not args.wait_lock or time.time() - t_w > 60 * args.wait_lock: print('EXIT_LOCKED', flush=True); sys.exit(0)
    time.sleep(30)
STOPHB = threading.Event()
def _hb():
    while not STOPHB.wait(30):
        try:
            if open(LK).read().strip() != JOB: print('LOCK_LOST', flush=True); os._exit(5)
            os.utime(LK, None)
        except Exception: pass
threading.Thread(target=_hb, daemon=True).start()
oA, sA = make_opt('A'); oB, sB = make_opt('B')
SP = f'{OUT}/state.pt'; upd = 0; t_start = time.time()
if os.path.exists(SP):
    st = torch.load(SP, map_location='cpu', weights_only=False); use_arm('B'); LZ.load(st['lora'])
    with torch.no_grad(): GA.copy_(st['gateA'].to(DEV)); GB.copy_(st['gateB'].to(DEV))
    oA.load_state_dict(st['optA']); sA.load_state_dict(st['schedA']); oB.load_state_dict(st['optB']); sB.load_state_dict(st['schedB']); upd = st['upd']
    random.setstate(st['py']); torch.set_rng_state(st['cpu']); torch.cuda.set_rng_state(st['cuda']); print('RESUMED upd', upd, flush=True)
print('train pairs', len(PAIRS), 'schedule over', NUPD, 'stop at', args.stop_at, 'gpu', GPU, 'dn', args.dn, 'job', JOB, flush=True)
for X in ('A', 'B'):
    if upd == 0 and not os.path.exists(f'{OUT}/arm{X}/val_step0.pt'): wsave_arm(f'{OUT}/arm{X}/val_step0.pt', X)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); dec2 = lambda p: (decode_comp(p[0]), decode_comp(p[1])); fut = EX.submit(dec2, PAIRS[ORDER[upd]]) if upd < args.stop_at else None
while upd < args.stop_at:
    if (time.time() - t_start) / 60 > args.max_min: print('STOP_FOR_TIME upd', upd, flush=True); break
    pa, pb = fut.result(); sa, sb = PAIRS[ORDER[upd]]
    if upd + 1 < args.stop_at: fut = EX.submit(dec2, PAIRS[ORDER[upd + 1]])
    t0 = time.time(); (ba, ca), (bb, cb) = plan_of(sa), plan_of(sb); RA = run_stream(sa, pa, ba, ca); RB = run_stream(sb, pb, bb, cb); del pa, pb; ts = time.time() - t0
    rr = {}
    for X, o_, s_ in (('A', oA, sA), ('B', oB, sB)):
        t1 = time.time(); rr[X] = update_arm(X, RA, RB, o_, s_); rr[X]['sec_update'] = round(time.time() - t1, 1)
    upd += 1
    r = dict(upd=upd, a=sa['target'], b=sb['target'], bud=[ba, bb], cond=[ca, cb], nT=[sa['nT'], sb['nT']], gpu=GPU, dn=args.dn, job=JOB, sec_streams=round(ts, 1), stream_parts=[{k: R_['info'][k] for k in ('sec_prep', 'sec_vision', 'sec_blind', 'sec_stream')} for R_ in (RA, RB)],
             armA=rr['A'], armB=rr['B'], sec_total=round(time.time() - t0, 1), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    print('UPD', json.dumps(r), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(r) + '\n'); del RA, RB; torch.cuda.empty_cache()
    if upd % args.val_every == 0 or upd == args.stop_at:
        for X in ('A', 'B'): wsave_arm(f'{OUT}/arm{X}/val_step{upd}.pt', X)
    use_arm('B')
    torch.save(dict(lora=LZ.state(), gateA=GA.detach().cpu().clone(), gateB=GB.detach().cpu().clone(), optA=oA.state_dict(), schedA=sA.state_dict(), optB=oB.state_dict(), schedB=sB.state_dict(), upd=upd,
                    py=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
if upd >= args.stop_at:
    CHK = dict(proj_equals_final=proj_equal_final(), ckpt_proj_equals_final={X: all(torch.equal(torch.load(f'{OUT}/arm{X}/val_step{args.stop_at}.pt', map_location='cpu', weights_only=False)[k], FINAL[k]) for k in FINAL if k != 'VIS_RMS') for X in ('A', 'B')})
    print('END_CHECK', json.dumps(CHK), flush=True); json.dump(CHK, open(f'{OUT}/end_check.json', 'w')); print('ALL_DONE', flush=True)
STOPHB.set()
try:
    if open(LK).read().strip() == JOB: os.remove(LK)
except Exception: pass
print('EXIT upd', upd, flush=True); sys.stdout.flush(); os._exit(0)
