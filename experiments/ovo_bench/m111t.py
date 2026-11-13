"""ovo-111 training (lead 2026-11-13, final). Trained: projector (start = ovo-107 val_step200, results/r107/train_qw), key/value LoRA of ovo-110
(rank 16, alpha 16, k_proj/v_proj of the 6 full-attention layers, active only while a segment's 10 tokens are written; B = 0 at the start) and
the zero-initialised gated segment attention of m111g.py (g per layer and query head, 6 x 8, g used directly, lr --gate_lr, no weight decay).
Data: 400 composed streams (data/vmt/streams_train_askall.json 300 + streams_train_extra.json 100; fillers + target + fillers, <= 51 segments,
section never merged, every video of the stream asked, question at the stream end). One update = one stream pair (partners of similar length).
Per stream (random.Random(seed_of(target) + 1000 * epoch)): detail budget from 2048/4096/8192; condition: 'del' (p 0.5; the evidence span
+- 1 s of each question's detail-store entries masked per layer and KV head, m111g.make_hm), 'mask' (p 0.25; the whole detail store masked),
'keep' (p 0.25). Both streams run once with CPU snapshots at every segment end; for every multiple-choice question of stream X: own route =
X's segment vectors in X's slots, negative = the partner's vectors in X's slots by time proportion, both read through the gated path.
loss = mean over the pair's questions of [CE of the correct letter, own route] + wc * [softplus(c_other - c_own)] on questions the blind test
(question at the question position, prompt prefix only, 3 option orders, right in >= 2 of 3 = answerable without the video) marks as needing
the video; c = log-prob of the correct letter normalised over the option letters. Gradients through the writes recomputed from the snapshots.
One optimiser step per pair; clipping 1.0 over all trained parameters. val_step<N>.pt (projector bf16 + VIS_RMS + LoRA fp32 + gate fp32) every
--val_every updates incl. step 0 and the end; state.pt for resume; a lock file with a heartbeat keeps a twin copy from running at the same time.
Modes: train | smoke (checks 1-4 + memory, see below) | valcache (snapshots of the 20 validation streams at --vbud) | val (one checkpoint on the
validation snapshots: per budget, conditions keep and del, reads none / own / other -> results/r111/train/val_<tag>/<target>.jsonl + gates.json)."""
import os, sys, json, time, math, random, argparse, hashlib, threading
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='train'); ap.add_argument('--init', default='results/r107/train_qw/val_step200.pt'); ap.add_argument('--out', default='results/r111/train')
ap.add_argument('--train', default='data/vmt/streams_train_askall.json,data/vmt/streams_train_extra.json'); ap.add_argument('--val', default='data/vmt/streams_val2.json'); ap.add_argument('--pick', default='results/r111/val_pick.json')
ap.add_argument('--buds', default='2048,4096,8192'); ap.add_argument('--vbud', default='2048,8192'); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--gate_lr', type=float, default=1e-2); ap.add_argument('--wc', type=float, default=1.0)
ap.add_argument('--val_every', type=int, default=50); ap.add_argument('--seed', type=int, default=111); ap.add_argument('--dn', default='auto'); ap.add_argument('--max_min', type=float, default=1e9)
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--ckpt', default=''); ap.add_argument('--tag', default='')
ap.add_argument('--smoke_stream', default='v_nKn2uQTVo-U'); ap.add_argument('--checks', default='1,2,3,4,5'); ap.add_argument('--pad', type=float, default=1.0); ap.add_argument('--s0b', default='results/r111/stage0b'); ap.add_argument('--strict4', type=int, default=0)
ap.add_argument('--pos', default=''); ap.add_argument('--cache', type=int, default=0); ap.add_argument('--wait_lock', type=float, default=0); ap.add_argument('--cache_wait_min', type=float, default=90); ap.add_argument('--cache_from', type=int, default=0); ap.add_argument('--live_after', type=float, default=90)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m104lib as _m4, m110lora as LZ, m111g as MG
LORAP = LZ.install(lm, FULL, 16, 16.0); LZ.patch_writes(_m6); GP = MG.GATE['g']
AV = f'{B}/data/vmt/all'; os.makedirs(f'{AV}/v2', exist_ok=True); _m4.VD = AV
GPU = torch.cuda.get_device_name(0)
if args.dn == 'auto': args.dn = 'torch' if 'H100' in GPU else 'fla'
OUT = f'{B}/{args.out}'; VC = f'{B}/results/r111/valcache'; os.makedirs(OUT, exist_ok=True); os.makedirs(VC, exist_ok=True); TC = f'{B}/results/r111/trcache'; os.makedirs(TC, exist_ok=True); random.seed(args.seed); torch.manual_seed(args.seed)
QF = {x['id']: x for x in json.load(open(f'{B}/data/vmt/qa_final.json'))}
seed_of = lambda s: int(hashlib.md5(s.encode()).hexdigest()[:6], 16)
proj = load_proj100(f'{B}/{args.init}')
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
    if RKA[FULL[0]].grad is not None:
        slA = sdA.clone().requires_grad_(True); recompute_writes(RX, slA, RKA, RVA); soA.backward(slA.grad)
    if nc and RKB[FULL[0]].grad is not None:
        slB = sdB.clone().requires_grad_(True); recompute_writes(RX, slB, RKB, RVB); soB.backward(slB.grad)
    set_dn('fla'); out['sec_writes'] += tw; out['sec_reads'] += tr; out['sec_recompute'] += time.time() - t0; out['n_contrast'] += nc
def nq_mc(s): return sum(q['fmt'] == 'mc' for q in s['qs'])
TRAINP = list(proj.parameters()) + LORAP + [GP]
def update(RA, RB, step=True, keep=None):
    out = dict(lq=[], lc_nv=[], acc_own=[], acc_own_nv=[], acc_other_nv=[], cond=[], sec_writes=0.0, sec_reads=0.0, sec_recompute=0.0, n_contrast=0); ntot = nq_mc(RA['s']) + nq_mc(RB['s'])
    accum(RA, RB, ntot, out, RA['cond']); accum(RB, RA, ntot, out, RB['cond'])
    nrm = lambda ps: float(torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in ps if p_.grad is not None))) if any(p_.grad is not None for p_ in ps) else 0.0
    gl, gg = nrm(LORAP), nrm([GP])
    if keep is not None:
        keep['proj'] = {n: (p_.grad.detach().float().cpu().clone() if p_.grad is not None else torch.zeros_like(p_.detach().float().cpu())) for n, p_ in proj.named_parameters()}
        keep['lora'] = LZ.named_grads(); keep['gate'] = {'g': GP.grad.detach().float().cpu().clone() if GP.grad is not None else torch.zeros_like(GP.detach().cpu())}; keep['lq'] = list(out['lq']); keep['lc'] = list(out['lc_nv'])
    gn = float(torch.nn.utils.clip_grad_norm_(TRAINP, 1.0))
    if step: opt.step(); sched.step()
    opt.zero_grad(set_to_none=True); m = lambda v: float(np.mean(v)) if v else None
    return dict(nq=ntot, n_contrast=out['n_contrast'], loss_qa=m(out['lq']), loss_contrast_nv=m(out['lc_nv']), loss=float(np.sum(out['lq']) / ntot + args.wc * np.sum(out['lc_nv']) / ntot), acc_own=m(out['acc_own']),
                acc_own_nv=m(out['acc_own_nv']), acc_other_nv=m(out['acc_other_nv']), gn=gn, gn_lora=gl, gn_gate=gg, lora_B_norm=float(torch.sqrt(sum((mm.B.detach() ** 2).sum() for mm in LZ.LORA['mods'].values()))),
                gate_absmax_per_layer=[round(float(v), 5) for v in GP.detach().abs().max(1).values], gate_mean_per_layer=[round(float(v), 5) for v in GP.detach().mean(1)],
                sec=dict(writes=round(out['sec_writes'], 1), reads=round(out['sec_reads'], 1), recompute=round(out['sec_recompute'], 1)))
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
if args.mode in ('valcache', 'val'):
    VS = json.load(open(f'{B}/{args.val}')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/{args.pick}'))['targets']; VB = [int(b) for b in args.vbud.split(',')]
    todo = [BYV[t] for j, t in enumerate(PK) if j % args.nparts == args.part]; print('mode', args.mode, 'part', args.part, 'streams', len(todo), 'gpu', GPU, flush=True)
    if args.mode == 'valcache':
        for s in todo:
            if all(os.path.exists(f"{VC}/{s['target']}_{b}.pt") for b in VB): continue
            t0 = time.time(); pairs = decode_comp(s); td = time.time() - t0
            for b in VB:
                if os.path.exists(f"{VC}/{s['target']}_{b}.pt"): continue
                R1 = stream_comp(s, pairs, b); t1 = time.time(); save_vc(R1, f"{VC}/{s['target']}_{b}.pt")
                print('VALCACHE', s['target'], b, json.dumps(dict(R1['info'], decode=round(td, 1), save=round(time.time() - t1, 1), nsnap=len({id(v) for v in R1['SNAP'].values()}), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
                del R1; torch.cuda.empty_cache()
            del pairs
        import resource; print('CPU_MAXRSS_GB', round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
    nl = load_ck(f'{B}/{args.ckpt}') if args.ckpt else (0, 0); VO = f'{OUT}/val_{args.tag}'; os.makedirs(VO, exist_ok=True); print('checkpoint', args.ckpt or args.init, 'lora tensors, gate loaded', nl, flush=True)
    if args.part == 0: json.dump(dict(ckpt=args.ckpt, gates=gates(), layers=FULL), open(f'{VO}/gates.json', 'w'))
    for s in todo:
        if os.path.exists(f"{VO}/{s['target']}.jsonl"): continue
        t0 = time.time(); LG = {q['id']: {} for q in s['qs'] if q['fmt'] == 'mc'}; DEL = {i: {} for i in LG}; info = {}; Wo = W_of(s); Wx = by_prop(W_of(BYV[s['partner']]), s['nT']); R1 = None
        for b in VB:
            R1 = load_vc(f"{VC}/{s['target']}_{b}.pt", s); reads(R1, Wo, Wx, LG, ('keep', 'del'), DEL); info[str(b)] = R1['info']
            if b != VB[-1]: del R1; torch.cuda.empty_cache()
        rows = rows_of(s, R1, LG, info, dict(ckpt=args.ckpt or args.init, total=round(time.time() - t0, 1)), DEL)
        with open(f"{VO}/{s['target']}.jsonl.tmp", 'w') as fo:
            for r_ in rows: fo.write(json.dumps(r_) + '\n')
        os.replace(f"{VO}/{s['target']}.jsonl.tmp", f"{VO}/{s['target']}.jsonl"); print('VALSTREAM', s['target'], len(rows) - 1, round(time.time() - t0, 1), flush=True); del R1; torch.cuda.empty_cache()
    print('ALL_DONE', flush=True); sys.exit(0)
if args.mode == 'diag':
    # ovo-111 diagnosis at one checkpoint (lead 2026-11-14), all reads in one job: A. segment-path attention of the own read (nothing deleted);
    # B. content controls: mean segment (each of the 10 entry positions averaged over all groups, K and V separately, put into every group) and
    # blank-input segment (WeMM vectors = 0 through the projector, written as usual), next to none / own / other; 2K / 8K x kept / deleted.
    VS = json.load(open(f'{B}/{args.val}')); BYV = {s['target']: s for s in VS}; PK = json.load(open(f'{B}/{args.pick}'))['targets']; VB = [int(b) for b in args.vbud.split(',')]
    nl = load_ck(f'{B}/{args.ckpt}'); VO = f'{OUT}/diag_{args.tag}'; os.makedirs(VO, exist_ok=True); proj.eval(); print('checkpoint', args.ckpt, 'loaded', nl, 'gpu', GPU, flush=True)
    G0 = GP.detach().clone(); CH = dict(gpu=GPU)
    @torch.no_grad()
    def secs(R1, s):
        so = proj(W_of(s)); sx = proj(by_prop(W_of(BYV[s['partner']]), s['nT'])); sz = proj(torch.zeros_like(W_of(s)))
        Ko, Vo, G = section_of(R1, so); Kx, Vx, _ = section_of(R1, sx); Kz, Vz, _ = section_of(R1, sz); assert len(G) == R1['nT']
        mean = lambda K: K.float().mean(0, keepdim=True).to(K.dtype).expand_as(K).contiguous()
        return {'own': sec_mean(Ko, Vo, G), 'other': sec_mean(Kx, Vx, G), 'mean': sec_mean({li: mean(Ko[li]) for li in FULL}, {li: mean(Vo[li]) for li in FULL}, G), 'zero': sec_mean(Kz, Vz, G)}, (Ko, Vo, G)
    t00 = time.time()
    for si, t in enumerate(PK):
        s = BYV[t]
        if os.path.exists(f"{VO}/{t}.jsonl"): continue
        t0 = time.time(); qs = [q for q in s['qs'] if q['fmt'] == 'mc']; LG = {q['id']: {} for q in qs}; AT = {q['id']: {} for q in qs}; info = {}; R1 = None
        for b in VB:
            R1 = load_vc(f"{VC}/{t}_{b}.pt", s); SEC, (Ko, Vo, G) = secs(R1, s); cache = R1['cache']; info[str(b)] = R1['info']
            if si == 0 and b == VB[0]:
                # smoke 1: mean segment on a section whose groups are all identical (group 0 copied) equals that section, bitwise
                same = {li: Ko[li][:1].expand_as(Ko[li]).contiguous() for li in FULL}; sameV = {li: Vo[li][:1].expand_as(Vo[li]).contiguous() for li in FULL}
                mean = lambda K: K.float().mean(0, keepdim=True).to(K.dtype).expand_as(K).contiguous()
                E1 = sec_mean(same, sameV, G); E2 = sec_mean({li: mean(same[li]) for li in FULL}, {li: mean(sameV[li]) for li in FULL}, G)
                CH['smoke1_section_bitwise'] = all(torch.equal(E1[0][li][0], E2[0][li][0]) and torch.equal(E1[0][li][1], E2[0][li][1]) for li in FULL)
                CH['smoke1_reads_bitwise'] = sum(rnd(qa_read(cache, R1['mp'], mcq(QF[q['id']]), *E1)[1]) == rnd(qa_read(cache, R1['mp'], mcq(QF[q['id']]), *E2)[1]) for q in qs); CH['smoke_n_q'] = len(qs)
                # smoke 2: g = 0 -> every read equals the no-segment read (kept and deleted)
                GP.data.zero_(); ok = 0; tot = 0
                for q in qs:
                    x = mcq(QF[q['id']])
                    for hm in (None, hm_of(R1, q)[0]):
                        with MG.deletion(hm):
                            n0 = rnd(qa_read(cache, R1['mp'], x)[1])
                            for k in SEC: ok += int(rnd(qa_read(cache, R1['mp'], x, *SEC[k])[1]) == n0); tot += 1
                GP.data.copy_(G0); CH['smoke2_g0_reads_equal_none'] = f'{ok}/{tot}'
                CH['pass'] = CH['smoke1_section_bitwise'] and CH['smoke1_reads_bitwise'] == len(qs) and ok == tot; print('CHECK', json.dumps(CH), flush=True)
                if not CH['pass']: sys.exit(3)
            with torch.no_grad():
                for q in qs:
                    x = mcq(QF[q['id']]); hmq = hm_of(R1, q)[0]
                    for pre, hm in (('', None), ('del_', hmq)):
                        with MG.deletion(hm):
                            LG[q['id']][f'{pre}none_{b}'] = rnd(qa_read(cache, R1['mp'], x)[1])
                            for k in SEC:
                                if pre == '' and k == 'own': MG.GATE['probe'] = {}
                                LG[q['id']][f'{pre}{k}_{b}'] = rnd(qa_read(cache, R1['mp'], x, *SEC[k])[1])
                                if pre == '' and k == 'own':
                                    pr = MG.GATE['probe']; MG.GATE['probe'] = None; ev = sorted(set(q['ev_segs'])); nG = len(G); a_ = {}
                                    for li in FULL:
                                        g_ = pr[li].reshape(MG.HQ, nG, GWS).sum(-1).numpy(); share = g_[:, ev].sum(1); order = np.argsort(-g_, 1); rank = np.argsort(order, 1)[:, ev].min(1) + 1
                                        ent = -(np.clip(g_, 1e-12, None) * np.log(np.clip(g_, 1e-12, None))).sum(1) / np.log(nG)
                                        a_[str(li)] = dict(share=[round(float(v), 5) for v in share], rank=[int(v) for v in rank], nent=[round(float(v), 4) for v in ent])
                                    AT[q['id']][str(b)] = dict(G=nG, n_ev=len(ev), **a_)
            if b != VB[-1]: del R1, SEC, Ko, Vo; torch.cuda.empty_cache()
        rows = [dict(kind='q', id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], whole=QF[q['id']]['whole'], dist=q['dist'], relpos=q['relpos'], ev_segs=q['ev_segs'],
                     **R1['BL'][q['id']], lg=dict(LG[q['id']], qonly=R1['QO'][q['id']]), att=AT[q['id']]) for q in qs]
        rows.append(dict(kind='stream', target=t, partner=s['partner'], nC=s['nC'], nT=s['nT'], t_q=s['t_q'], pieces=len(s['pieces']), info=info, gpu=GPU, ckpt=args.ckpt, gates=gates(), total=round(time.time() - t0, 1)))
        with open(f"{VO}/{t}.jsonl.tmp", 'w') as fo:
            for r_ in rows: fo.write(json.dumps(r_) + '\n')
        os.replace(f"{VO}/{t}.jsonl.tmp", f"{VO}/{t}.jsonl"); print('DIAGSTREAM', t, len(qs), round(time.time() - t0, 1), flush=True); del R1; torch.cuda.empty_cache()
    print('ALL_DONE', round(time.time() - t00), flush=True); sys.exit(0)
NUPD = len(PAIRS)
opt = torch.optim.AdamW([dict(params=list(proj.parameters()), lr=args.lr, weight_decay=0.01), dict(params=LORAP, lr=args.lr, weight_decay=0.01), dict(params=[GP], lr=args.gate_lr, weight_decay=0.0)], lr=args.lr)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, NUPD))))))
ORDER = list(range(len(PAIRS))); random.Random(args.seed).shuffle(ORDER)
if args.mode == 'produce':
    # stream states of the training pairs at training-order positions --pos a:b (same stream as in training: budget from plan_of; blind test included)
    a_, b_ = [int(x) for x in args.pos.split(':')]; print('produce positions', a_, b_, 'gpu', GPU, flush=True); t00 = time.time()
    for p in range(a_, min(b_, len(PAIRS))):
        for s in PAIRS[ORDER[p]]:
            if os.path.exists(f"{TC}/{s['target']}.ok"): continue
            t0 = time.time(); pairs = decode_comp(s); td = time.time() - t0; bud, cond = plan_of(s)
            R1 = stream_comp(s, pairs, bud); del pairs; t1 = time.time(); save_vc(R1, f"{TC}/{s['target']}.pt"); tsv = time.time() - t1
            rec = dict(pos=p, target=s['target'], bud=bud, cond=cond, nT=s['nT'], decode=round(td, 1), save=round(tsv, 1), gb=round(os.path.getsize(f"{TC}/{s['target']}.pt") / 1e9, 2), gpu=GPU, job=os.environ.get('SLURM_JOB_ID'), **{k: R1['info'][k] for k in ('sec_prep', 'sec_vision', 'sec_blind', 'sec_stream')})
            json.dump(rec, open(f"{TC}/{s['target']}.ok", 'w')); open(f'{OUT}/produce.jsonl', 'a').write(json.dumps(rec) + '\n'); print('PRODUCED', json.dumps(rec), flush=True); del R1; torch.cuda.empty_cache()
    print('ALL_DONE', round(time.time() - t00), flush=True); sys.exit(0)
if args.mode == 'cachecheck':
    # one update from saved-and-reloaded stream states vs the same update from the live streams, same card, same parameters (g, B random)
    for m_ in proj.modules():
        if isinstance(m_, nn.Dropout): m_.p = 0.0
    gG = torch.Generator().manual_seed(1104)
    with torch.no_grad():
        GP.copy_((torch.randn(GP.shape, generator=gG) * 0.1).to(DEV))
        for mm in LZ.LORA['mods'].values(): mm.B.data.copy_((torch.randn(mm.B.shape, generator=gG) * 0.01).to(mm.B.device))
    CH = dict(gpu=GPU); proj.train()
    sa, sb = PAIRS[ORDER[0]]; CH['pair'] = [sa['target'], sb['target'], sa['nT'], sb['nT']]; RL = {}
    for s in (sa, sb):
        bud, cond = plan_of(s); R1 = run_stream(s, decode_comp(s), bud, cond); t1 = time.time(); save_vc(R1, f"{TC}/chk_{s['target']}.pt"); CH[f"save_sec_{s['target']}"] = round(time.time() - t1, 1); RL[s['target']] = R1; CH[f"cond_bud_{s['target']}"] = [cond, bud]
    k1 = {}; r1 = update(RL[sa['target']], RL[sb['target']], step=False, keep=k1); del RL; torch.cuda.empty_cache(); RC = {}
    for s in (sa, sb):
        t1 = time.time(); R1 = load_vc(f"{TC}/chk_{s['target']}.pt", s); R1['W'] = W_of(s); R1['cond'] = plan_of(s)[1]; RC[s['target']] = R1; CH[f"load_sec_{s['target']}"] = round(time.time() - t1, 1); CH[f"gb_{s['target']}"] = round(os.path.getsize(f"{TC}/chk_{s['target']}.pt") / 1e9, 2)
    k2 = {}; r2 = update(RC[sa['target']], RC[sb['target']], step=False, keep=k2)
    def rel(a, b): num = sum(float((a[n] - b[n]).pow(2).sum()) for n in a); den = sum(float(b[n].pow(2).sum()) for n in a); return (num / max(den, 1e-30)) ** 0.5
    CH['n_q'] = r1['nq']; CH['losses_qa_bitwise'] = k1['lq'] == k2['lq']; CH['losses_contrast_bitwise'] = k1['lc'] == k2['lc']
    for nm in ('proj', 'lora', 'gate'): CH[f'{nm}_grad_rel_l2'] = rel(k2[nm], k1[nm]); CH[f'{nm}_grad_bitwise'] = all(torch.equal(k1[nm][n], k2[nm][n]) for n in k1[nm])
    CH['pass'] = CH['losses_qa_bitwise'] and CH['losses_contrast_bitwise'] and max(CH['proj_grad_rel_l2'], CH['lora_grad_rel_l2'], CH['gate_grad_rel_l2']) < 0.01
    for s in (sa, sb): os.remove(f"{TC}/chk_{s['target']}.pt")
    print('CHECK', json.dumps(CH), flush=True); print('ALL_DONE', flush=True); sys.exit(0 if CH['pass'] else 3)
if args.mode == 'smoke':
    CK = set(args.checks.split(',')); CH = dict(gpu=GPU)
    for m_ in proj.modules():
        if isinstance(m_, nn.Dropout): m_.p = 0.0
    VS = json.load(open(f'{B}/data/vmt/streams_val.json')); BYV = {s['target']: s for s in VS}; s = BYV[args.smoke_stream]
    eqd = lambda A, Bq, ka, kb: sum(A[i][ka] == Bq[i][kb] for i in A)
    if CK & {'1', '2', '4'}:
        R1 = stream_comp(s, decode_comp(s), 2048); Wo = W_of(s); Wx = by_prop(W_of(BYV[s['partner']]), s['nT'])
        L1 = {q['id']: {} for q in s['qs'] if q['fmt'] == 'mc'}; D1 = {i: {} for i in L1}; reads(R1, Wo, Wx, L1, ('keep', 'mask', 'del'), D1); n = len(L1); CH['stream'] = s['target']; CH['n_q'] = n
        # check 1: g = 0, B = 0 -> every read with a section equals the read without one, bitwise (same card, same job)
        CH['check1_g0_B0_bitwise_equal_to_no_section'] = {f'{p}{k}': eqd(L1, L1, f'{p}{k}_2048', f'{p}none_2048') for p in ('', 'masked_', 'del_') for k in ('own', 'other')}
        CH['check1_pass'] = all(v == n for v in CH['check1_g0_B0_bitwise_equal_to_no_section'].values())
        S0 = {json.loads(l)['id']: json.loads(l) for l in open(f"{B}/results/r111/stage0/{s['target']}.jsonl") if json.loads(l)['kind'] == 'q'}
        S0B = [json.loads(l) for l in open(f"{B}/{args.s0b}/{s['target']}.jsonl")]; S0Bq = {r['id']: r for r in S0B if r['kind'] == 'q'}; g0b = [r for r in S0B if r['kind'] == 'stream'][0]['gpu']
        CH['info_vs_stage0_none_bitwise'] = eqd(L1, {i: S0[i]['lg'] for i in L1}, 'none_2048', 'none_2048'); CH['info_vs_stage0_masked_none_bitwise'] = eqd(L1, {i: S0[i]['lg'] for i in L1}, 'masked_none_2048', 'masked_none_2048')
        # check 4: deletion mask = stage 0b (entries masked per layer equal; read without section equal to stage-0b's del_none)
        CH['check4_masked_per_layer_equal_stage0b'] = sum(D1[i]['2048']['masked_per_layer'] == S0Bq[i]['deleted']['2048']['masked_per_layer'] for i in L1)
        CH['check4_del_none_bitwise_equal_stage0b'] = eqd(L1, {i: S0Bq[i]['lg'] for i in L1}, 'del_none_2048', 'del_none_2048'); CH['check4_del_none_same_right_wrong'] = sum(int(np.argmax(L1[i]['del_none_2048']) == np.argmax(S0Bq[i]['lg']['del_none_2048'])) for i in L1)
        CH['check4_del_none_maxabs_vs_stage0b'] = max(max(abs(a - b) for a, b in zip(L1[i]['del_none_2048'], S0Bq[i]['lg']['del_none_2048'])) for i in L1); CH['check4_stage0b_gpu'] = g0b
        CH['check4_pass'] = CH['check4_masked_per_layer_equal_stage0b'] == n and CH['check4_del_none_bitwise_equal_stage0b'] == n
        if args.strict4 and not CH['check4_pass']: print('CHECK', json.dumps(CH), flush=True); sys.exit(3)
        if '2' in CK:
            # check 2: g != 0, random B -> reads without a section unchanged bitwise; reads with a section change
            gG = torch.Generator().manual_seed(1102)
            with torch.no_grad():
                GP.copy_((torch.randn(GP.shape, generator=gG) * 0.1).to(DEV))
                for mm in LZ.LORA['mods'].values(): mm.B.data.copy_((torch.randn(mm.B.shape, generator=gG) * 0.01).to(mm.B.device))
            L2 = {i: {} for i in L1}; reads(R1, Wo, Wx, L2, ('keep', 'mask', 'del'))
            CH['check2_no_section_reads_bitwise_unchanged'] = {f'{p}none': eqd(L1, L2, f'{p}none_2048', f'{p}none_2048') for p in ('', 'masked_', 'del_')}
            CH['check2_section_reads_changed'] = {f'{p}{k}': n - eqd(L1, L2, f'{p}{k}_2048', f'{p}{k}_2048') for p in ('', 'masked_', 'del_') for k in ('own', 'other')}
            CH['check2_pass'] = all(v == n for v in CH['check2_no_section_reads_bitwise_unchanged'].values())
        del R1; torch.cuda.empty_cache()
    if '3' in CK:
        # check 3: one-pass update (snapshots, two-stage gradient) vs a live-stream reference (writes inside the stream with grad), g and B random, condition del
        gG = torch.Generator().manual_seed(1103)
        with torch.no_grad():
            GP.copy_((torch.randn(GP.shape, generator=gG) * 0.1).to(DEV))
            for mm in LZ.LORA['mods'].values(): mm.B.data.copy_((torch.randn(mm.B.shape, generator=gG) * 0.01).to(mm.B.device))
        sa, sb = min(PAIRS, key=lambda p: p[0]['nT'] + p[1]['nT']); pa, pb = decode_comp(sa), decode_comp(sb); CH['check3_pair'] = [sa['target'], sb['target'], sa['nT'], sb['nT']]
        def ref_side(s_, sp_, pairs_, ntot):
            Bc = build_inp_pairs(pairs_); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp_ = maxpos(S, nC - 1); VCc = vision_all(S); starts = torch.tensor([x[0] for x in S['spans']], device=DEV)
            kends = s_['kends']; nT = len(kends); SIDE_AT = {}
            for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
            soA = proj(W_of(s_)); soB = proj(by_prop(W_of(sp_), nT)); RAW = {'A': [None] * nT, 'B': [None] * nT}; TM = tmpl_cache()
            def hook(k, cache):
                if k not in SIDE_AT: return
                p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
                for t in SIDE_AT[k]:
                    for nm, so_ in (('A', soA), ('B', soB)):
                        set_kv(TM, {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in FULL}); set_lin(TM, {i: (r.clone(), cv.clone()) for i, (r, cv) in lin_states(cache).items()})
                        N0 = {li: TM.layers[li].keys.shape[2] for li in FULL}
                        with torch.enable_grad(), LZ.on():
                            set_dn(args.dn); lm(inputs_embeds=torch.cat([EV[:1], so_[t], EV[1:]])[None], position_ids=p, past_key_values=TM, use_cache=True); set_dn('fla')
                            RAW[nm][t] = {li: (TM.layers[li].keys[:, :, N0[li]:], TM.layers[li].values[:, :, N0[li]:]) for li in FULL}
            nsched = [min(2048, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
            with torch.no_grad(): cache, lay, st = MG.stream100b(S, seed_of(s_['target']), VCc, nsched, nsec, hook=hook)
            del VCc; G = groups_for(nT)
            EA = sec_mean({li: torch.cat([RAW['A'][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW['A'][t][li][1] for t in range(nT)]) for li in FULL}, G)
            EB = sec_mean({li: torch.cat([RAW['B'][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW['B'][t][li][1] for t in range(nT)]) for li in FULL}, G)
            R_ = dict(s=s_, cache=cache, lay=lay, starts=starts); BLr = stream_comp(s_, pairs_, 2048)['BL']; tot = 0.0; lq_, lc_ = [], []
            for q in s_['qs']:
                if q['fmt'] != 'mc': continue
                x = mcq(QF[q['id']]); u_ = BLr[q['id']]['blind'] == 0
                with MG.deletion(hm_of(R_, q)[0]):
                    set_dn(args.dn); ce, sco = qa_read(cache, mp_, x, *EA)
                    if u_: _, scx = qa_read(cache, mp_, x, *EB); lco = Fn.softplus(scx.log_softmax(-1)[x['gt']] - sco.log_softmax(-1)[x['gt']]); lc_.append(float(lco))
                    else: lco = torch.zeros((), device=DEV)
                    tot = tot + (ce + args.wc * lco) / ntot; lq_.append(float(ce)); set_dn('fla')
            set_dn(args.dn); tot.backward(); set_dn('fla'); del S, cache, RAW; torch.cuda.empty_cache(); return lq_, lc_
        proj.train(); torch.cuda.reset_peak_memory_stats(); ntot = nq_mc(sa) + nq_mc(sb)
        try:
            t0 = time.time(); la, lca = ref_side(sa, sb, pa, ntot); lb, lcb = ref_side(sb, sa, pb, ntot); CH['check3_ref_sec'] = round(time.time() - t0, 1); CH['check3_ref_GB_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            gref = dict(proj={n: (p_.grad.detach().float().cpu().clone() if p_.grad is not None else torch.zeros_like(p_.detach().float().cpu())) for n, p_ in proj.named_parameters()}, lora=LZ.named_grads(), gate={'g': GP.grad.detach().float().cpu().clone()})
            opt.zero_grad(set_to_none=True)
            RA = run_stream(sa, pa, 2048, 'del'); RB = run_stream(sb, pb, 2048, 'del'); k1 = {}; update(RA, RB, step=False, keep=k1)
            def rel(a, b): num = sum(float((a[n] - b[n]).pow(2).sum()) for n in a); den = sum(float(b[n].pow(2).sum()) for n in a); return (num / max(den, 1e-30)) ** 0.5
            CH['check3_n_q'] = ntot; CH['check3_loss_qa_maxabs'] = max(abs(a - b) for a, b in zip(k1['lq'], la + lb)); CH['check3_loss_contrast_maxabs'] = max([abs(a - b) for a, b in zip(k1['lc'], lca + lcb)] or [0.0])
            CH['check3_gate_grad_rel_l2'] = rel(k1['gate'], gref['gate']); CH['check3_lora_grad_rel_l2'] = rel(k1['lora'], gref['lora']); CH['check3_proj_grad_rel_l2'] = rel(k1['proj'], gref['proj'])
            CH['check3_grad_norms_ref'] = dict(gate=float(gref['gate']['g'].norm()), lora=sum(float(v.pow(2).sum()) for v in gref['lora'].values()) ** 0.5, proj=sum(float(v.pow(2).sum()) for v in gref['proj'].values()) ** 0.5)
            CH['check3_pass'] = max(CH['check3_gate_grad_rel_l2'], CH['check3_lora_grad_rel_l2']) < 0.01; del RA, RB
        except Exception as e_:
            import traceback; CH['check3_error'] = traceback.format_exc()[-1500:]; print('CHECK3_ERROR', CH['check3_error'], flush=True); opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    if '5' in CK:
        # memory and time: 2 real updates (from the true start: g = 0, B = 0) on the longest pair at 8192, condition del
        with torch.no_grad():
            GP.zero_()
            for mm in LZ.LORA['mods'].values(): mm.B.data.zero_()
        torch.cuda.reset_peak_memory_stats(); sa, sb = max(PAIRS, key=lambda p: p[0]['nT'] + p[1]['nT']); t0 = time.time()
        RA = run_stream(sa, decode_comp(sa), 8192, 'del'); RB = run_stream(sb, decode_comp(sb), 8192, 'del'); CH['check5_sec_two_streams'] = round(time.time() - t0, 1); CH['check5_pair'] = [sa['target'], sb['target'], sa['nT'], sb['nT']]
        proj.train()
        for u in range(2):
            t0 = time.time(); r = update(RA, RB, step=True); r['sec_update'] = round(time.time() - t0, 1); print('SMOKE_UPDATE', u + 1, json.dumps(r), flush=True)
        import resource; CH['check5_GB_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1); CH['cpu_maxrss_GB'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)
    print('CHECK', json.dumps(CH), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
# ---------------- train (lock with heartbeat: a twin copy that starts while this one runs exits at once)
LK = f'{OUT}/lock'; JOB = os.environ.get('SLURM_JOB_ID', 'local')
def _take():
    """atomic lock (O_CREAT | O_EXCL); a lock whose heartbeat is older than 180 s is stale and removed first; a requeued job reclaims its own lock."""
    for _ in range(3):
        try:
            fd = os.open(LK, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, JOB.encode()); os.close(fd); return True
        except FileExistsError:
            try: holder = open(LK).read().strip(); age = time.time() - os.path.getmtime(LK)
            except FileNotFoundError: continue
            if holder == JOB: os.utime(LK, None); return True
            if age < 180: print('LOCKED_BY_OTHER', holder, round(age), flush=True); return False
            try: os.rename(LK, f'{LK}.stale.{JOB}')   # only one job wins the rename of a stale lock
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
SP = f'{OUT}/state.pt'; upd = 0; t_start = time.time()
order = ORDER
if os.path.exists(SP):
    st = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(st['proj']); LZ.load(st['lora']); MG.gate_load(st['gate']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); upd = st['upd']
    random.setstate(st['py']); torch.set_rng_state(st['cpu']); torch.cuda.set_rng_state(st['cuda']); print('RESUMED upd', upd, flush=True)
proj.train(); print('train pairs', len(PAIRS), 'updates planned', NUPD, 'gpu', GPU, 'dn', args.dn, 'job', JOB, flush=True)
if upd == 0 and not os.path.exists(f'{OUT}/val_step0.pt'): wsave(f'{OUT}/val_step0.pt')
from concurrent.futures import ThreadPoolExecutor
STOPLD = threading.Event()
def ld2(p, pos):   # cached mode: wait for the producer's files, read them on CPU (I/O timed); positions before --cache_from are streamed live
    if pos < args.cache_from: return ('live', decode_comp(p[0]), decode_comp(p[1]))
    t0_ = time.time()   # a pair the producers have not finished within --live_after seconds is streamed live (training never idles)
    while not all(os.path.exists(f"{TC}/{s_['target']}.ok") for s_ in p):
        if STOPLD.is_set(): raise RuntimeError('stopped')
        if time.time() - t0_ > args.live_after: print('LIVE_FALLBACK pos', pos, flush=True); return ('live', decode_comp(p[0]), decode_comp(p[1]))
        time.sleep(10)
    out = []
    for s_ in p:
        t0_ = time.time()
        while not os.path.exists(f"{TC}/{s_['target']}.ok"):
            if time.time() - t0_ > args.cache_wait_min * 60 or STOPLD.is_set(): raise RuntimeError('cache wait stopped ' + s_['target'])
            time.sleep(20)
        tw_ = time.time() - t0_; t1_ = time.time(); d_ = torch.load(f"{TC}/{s_['target']}.pt", map_location='cpu', weights_only=False); out.append((d_, round(tw_, 1), round(time.time() - t1_, 1)))
    return out
EX = ThreadPoolExecutor(1); dec2 = ld2 if args.cache else (lambda p, pos: (decode_comp(p[0]), decode_comp(p[1]))); fut = EX.submit(dec2, PAIRS[order[upd]], upd) if upd < NUPD else None
def from_cpu(d, s, cond):
    d['cache'] = cache_from(d.pop('END')); d['s'] = s; d['starts'] = d['starts'].to(DEV); d['lay'] = [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in L_.items()} for L_ in d['lay']]; d['W'] = W_of(s); d['cond'] = cond; return d
while upd < NUPD:
    if (time.time() - t_start) / 60 > args.max_min: print('STOP_FOR_TIME upd', upd, flush=True); break
    if os.path.exists(f'{OUT}/STOP_AT') and upd >= int(open(f'{OUT}/STOP_AT').read().strip()):   # lead's decision on the number of updates (file, can be raised)
        if not os.path.exists(f'{OUT}/val_step{upd}.pt'): wsave(f'{OUT}/val_step{upd}.pt')
        if not os.path.exists(f'{OUT}/final.pt'): wsave(f'{OUT}/final.pt')
        print('STOP_AT reached upd', upd, flush=True); STOPLD.set(); break
    import concurrent.futures as _cf
    try: got = fut.result(timeout=max(1.0, args.max_min * 60 - (time.time() - t_start)))
    except _cf.TimeoutError: print('STOP_WAITING_FOR_INPUT upd', upd, flush=True); STOPLD.set(); break
    sa, sb = PAIRS[order[upd]]
    if got[0] == 'live': pa, pb = got[1], got[2]; live = True
    else: pa, pb = got; live = not args.cache
    if upd + 1 < NUPD: fut = EX.submit(dec2, PAIRS[order[upd + 1]], upd + 1)
    t0 = time.time(); (ba, ca), (bb, cb) = plan_of(sa), plan_of(sb); io = None
    if not live:
        (da, wa, la), (db, wb, lb) = pa, pb; assert da['bud'] == ba and db['bud'] == bb; RA = from_cpu(da, sa, ca); RB = from_cpu(db, sb, cb); io = dict(wait=[wa, wb], read=[la, lb])
    else: RA = run_stream(sa, pa, ba, ca); RB = run_stream(sb, pb, bb, cb)
    del pa, pb; ts = time.time() - t0
    r = update(RA, RB); upd += 1
    r.update(upd=upd, a=sa['target'], b=sb['target'], bud=[ba, bb], cond=[ca, cb], nT=[sa['nT'], sb['nT']], gpu=GPU, dn=args.dn, job=JOB, lr=sched.get_last_lr()[0], sec_streams=round(ts, 1), io=io, stream_parts=[{k: RA['info'][k] for k in ('sec_prep', 'sec_vision', 'sec_blind', 'sec_stream')}, {k: RB['info'][k] for k in ('sec_prep', 'sec_vision', 'sec_blind', 'sec_stream')}],
             sec_update=round(time.time() - t0, 1), gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    print('UPD', json.dumps(r), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(r) + '\n'); del RA, RB; torch.cuda.empty_cache()
    if args.cache and not live:
        for s_ in (sa, sb):
            for ext in ('.pt', '.ok'):
                try: os.remove(f"{TC}/{s_['target']}{ext}")
                except FileNotFoundError: pass
    if upd % args.val_every == 0 or upd == NUPD: wsave(f'{OUT}/val_step{upd}.pt')
    torch.save(dict(proj=proj.state_dict(), lora=LZ.state(), gate=MG.gate_state(), opt=opt.state_dict(), sched=sched.state_dict(), upd=upd, py=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
if upd == NUPD: wsave(f'{OUT}/final.pt'); print('ALL_DONE', flush=True)
STOPHB.set()
try:
    if open(LK).read().strip() == JOB: os.remove(LK)
except Exception: pass
STOPLD.set(); print('EXIT upd', upd, flush=True); sys.stdout.flush(); os._exit(0)
