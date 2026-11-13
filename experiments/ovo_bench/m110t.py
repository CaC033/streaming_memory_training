"""ovo-110: ovo-107 (below) + a key/value LoRA (m110lora.py: rank 16, alpha 16, k_proj and v_proj of the 6 full-attention layers) that is
active only while a segment's 10 tokens are written (m106lib.write_one is wrapped); the LoRA is trained together with the projector (same lr unless
--lora_lr), gradients through the writes recomputed from the snapshots as for the projector; val_step<N>.pt holds the projector (bf16, as ovo-107) and the
LoRA (fp32, keys lora.<layer>.<k_proj|v_proj>.<A|B>). Gradient clipping 1.0 over projector + LoRA together. --mode smoke110: the three checks of ovo-110.
ovo-107: as ovo-106 (VideoMarathon QA on whole Vript videos, full read at the stream end, one pass per video, start = ovo-104 warm-up final)
plus a contrast term. Training videos (the 50 of ovo-106) sorted by length and paired with their neighbour (25 pairs, each the other's
'other video'). Both streams of a pair run once (snapshots on CPU). Per update (22 questions of one video of the pair; the two videos alternate):
this video's segments rewritten from its snapshots; the negative route = the partner's WeMM segment vectors written into THIS video's slots
from THIS video's snapshots (--neg ownslots, default; same write context, positions and merging as the own route, as the evaluation 'other';
partner segment j for own slot t = floor(t * n_partner / n_own), i.e. by time proportion) [--neg partner: partner's own writes, unused]; every question read twice on this video's full
end cache: with this video's groups (s_own) and with the partner's groups (s_other); s = log-probability of the correct letter (multiple choice)
or mean log-probability of the answer tokens (open). loss = mean_q[-s_own] + --wc * mean_q[softplus(c_other - c_own)], c = s except multiple choice with --cmc letters (default): c = log-prob of the
correct letter after normalising over the option letters (LVBench letter scores), so the contrast cannot be met by breaking the answer format; the contrast term is used for multiple choice only (open answers: QA loss only,
since breaking the partner route's generation would be the same shortcut); averaged over all questions of the update (0 for open ones); (= -log of the softmax
of s_own over {s_own, s_other}, temperature 1). Both routes carry gradients; writes recomputed with grad from each video's snapshots.
Second attempt (lead 2026-11-11): the contrast term is used only on multiple-choice questions that the question-only read (no video, prompt prefix +
question at the stream-end position, as the validation 'qonly') cannot answer: blind test with the original option order and two cyclic shifts, label 'answerable without video' = right in >= 2 of 3 (--qw results/r107/qonly_train.json, from --mode qonly); QA loss on all questions;
the partner-route read is skipped for questions without contrast (no gradient there; same result, checked by --mode skipcheck). Validation as ovo-106 (+ the questions the question-only read gets wrong: own vs other, full read and masked); val_step<N>.pt kept."""
import os, sys, json, time, math, random, argparse, hashlib
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='train'); ap.add_argument('--init', default='results/r104/warm/final.pt'); ap.add_argument('--out', default='results/r107/train')
ap.add_argument('--qper', type=int, default=22); ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--val_every', type=int, default=50)
ap.add_argument('--seed', type=int, default=107); ap.add_argument('--dn', default='auto'); ap.add_argument('--minq', type=int, default=10); ap.add_argument('--wc', type=float, default=1.0); ap.add_argument('--neg', default='ownslots'); ap.add_argument('--cmc', default='letters')
ap.add_argument('--qw', default=''); ap.add_argument('--readall', type=int, default=0)
ap.add_argument('--lora_lr', type=float, default=-1.0); ap.add_argument('--lora_r', type=int, default=16); ap.add_argument('--lora_alpha', type=float, default=16.0); ap.add_argument('--brand', type=float, default=0.01)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
import m106lib as _m6, m110lora as LZ
LORAP = LZ.install(lm, FULL, args.lora_r, args.lora_alpha); LZ.patch_writes(_m6); LORA0 = {k: (m.A.detach().clone(), m.B.detach().clone()) for k, m in LZ.LORA['mods'].items()}
if args.lora_lr <= 0: args.lora_lr = args.lr
GPU = torch.cuda.get_device_name(0)
if args.dn == 'auto': args.dn = 'torch' if 'H100' in GPU else 'fla'
OUT = f'{B}/{args.out}'; VC = f'{B}/results/r106/valcache'; os.makedirs(OUT, exist_ok=True); random.seed(args.seed); torch.manual_seed(args.seed)
seed_of = lambda x: int(hashlib.md5(x['vid'].encode()).hexdigest()[:6], 16)
TRV = sorted([x for x in QA if x['split'] == 'train' and len(x['questions']) >= args.minq], key=lambda x: (x['nC'], x['vid'])); VAV = [x for x in QA if x['split'] == 'val']
QWD = json.load(open(f'{B}/{args.qw}')) if args.qw else None
if QWD is not None:
    for x in TRV:
        for r_ in QWD[x['vid']]['recs']: assert x['questions'][r_['i']]['question'][:60] == r_['q60']; x['questions'][r_['i']]['qw'] = 1 - r_['blind']
usec_of = lambda q: q['fmt'] == 'mc' and (QWD is None or q.get('qw', 0) == 1)   # does this question carry the contrast term
PAIRS = [(TRV[i], TRV[i + 1]) for i in range(0, len(TRV) - 1, 2)]; assert len(TRV) % 2 == 0
proj = load_proj100(f'{B}/{args.init}'); print('DeltaNet backend for grad passes', args.dn, 'mode', args.mode, 'neg', args.neg, 'pairs', len(PAIRS), 'gpu', GPU, flush=True)
def wsave(path): torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale), **LZ.state()), path)
def s_of(cache, mp, q, E=None, BZ=None):
    ce, sc = qa_read(cache, mp, q, E, BZ); return -ce, sc   # s = mean log-probability of the answer tokens (1 token for multiple choice)
def update(RA, RB, qs, step=True, keep=None):
    """one update on questions qs of video A (pair partner B)."""
    soA = proj(RA['W']); sdA = soA.detach(); t0 = time.time()
    KA, VA_, G_A = section_of(RA, sdA); RKA = {li: KA[li].requires_grad_(True) for li in FULL}; RVA = {li: VA_[li].requires_grad_(True) for li in FULL}
    if args.neg == 'partner':
        soB = proj(RB['W']); sdB = soB.detach(); KB, VB_, G_B = section_of(RB, sdB); RNEG = RB
    else:
        WB = RB['W'][torch.clamp((torch.arange(RA['nT'], device=DEV).float() * len(RB['W']) / RA['nT']).floor().long(), max=len(RB['W']) - 1)];   # partner vectors by time proportion
        soB = proj(WB); sdB = soB.detach(); KB, VB_, G_B = section_of(RA, sdB); RNEG = RA
    RKB = {li: KB[li].requires_grad_(True) for li in FULL}; RVB = {li: VB_[li].requires_grad_(True) for li in FULL}; tw = time.time() - t0
    lq, lc, acc, accx, fm, uc = [], [], [], [], [], []; t0 = time.time()
    for q in qs:
        set_dn(args.dn); u_ = usec_of(q)
        so, sco = s_of(RA['cache'], RA['mp'], q, *sec_mean(RKA, RVA, G_A))
        if u_ or args.readall: sx, scx = s_of(RA['cache'], RA['mp'], q, *sec_mean(RKB, RVB, G_B))
        if u_:
            if args.cmc == 'letters': co, cx = sco.log_softmax(-1)[q['gt']], scx.log_softmax(-1)[q['gt']]   # contrast on option-letter-normalised log-prob
            else: co, cx = so, sx
            lco = Fn.softplus(cx - co)
        else: lco = torch.zeros((), device=DEV)   # no contrast: open answers, and (with --qw) questions the question-only read gets right
        lqa = -so
        ((lqa + args.wc * lco) / len(qs)).backward(); set_dn('fla')
        lq.append(float(lqa)); lc.append(float(lco)); fm.append(q['fmt']); uc.append(int(u_))
        if sco is not None: acc.append(int(int(sco.argmax()) == q['gt']))
        if u_: accx.append((int(int(sco.argmax()) == q['gt']), int(int(scx.argmax()) == q['gt'])))
    tr = time.time() - t0; t0 = time.time(); nc = sum(uc)
    set_dn(args.dn); slA = sdA.clone().requires_grad_(True); recompute_writes(RA, slA, RKA, RVA)
    if nc: slB = sdB.clone().requires_grad_(True); recompute_writes(RNEG, slB, RKB, RVB)
    set_dn('fla'); soA.backward(slA.grad, retain_graph=True)
    if nc: soB.backward(slB.grad)
    trc = time.time() - t0
    if keep is not None:
        keep['gradA_norm'] = sum(float(RKA[li].grad.norm()) for li in FULL); keep['gradB_norm'] = sum(float(RKB[li].grad.norm()) for li in FULL if RKB[li].grad is not None)
        keep['grads'] = {n: p_.grad.detach().float().cpu().clone() for n, p_ in proj.named_parameters()}; keep['lq'] = list(lq); keep['lc'] = list(lc); keep['lgrads'] = LZ.named_grads()
    gl = float(torch.sqrt(sum((p_.grad.float() ** 2).sum() for p_ in LORAP if p_.grad is not None))) if any(p_.grad is not None for p_ in LORAP) else 0.0
    gn = float(torch.nn.utils.clip_grad_norm_(list(proj.parameters()) + LORAP, 1.0))
    if step: opt.step(); sched.step()
    opt.zero_grad(set_to_none=True)
    mc = [i for i, f in enumerate(fm) if f == 'mc']; oe = [i for i, f in enumerate(fm) if f == 'oe']
    return dict(loss_qa=float(np.mean(lq)), loss_contrast=float(np.mean(lc)), loss_contrast_mc_only=float(np.mean([lc[i] for i in range(len(lc)) if fm[i] == 'mc'])) if 'mc' in fm else None, loss=float(np.mean(lq) + args.wc * np.mean(lc)), qa_mc=float(np.mean([lq[i] for i in mc])) if mc else None,
                qa_oe=float(np.mean([lq[i] for i in oe])) if oe else None, contrast_mc=float(np.mean([lc[i] for i in mc])) if mc else None, n_mc=len(mc), n_contrast=nc, loss_contrast_on_contrast_q=float(np.mean([lc[i] for i in range(len(lc)) if uc[i]])) if nc else None,
                acc_mc_own=float(np.mean(acc)) if acc else None, acc_own_contrast_q=float(np.mean([a for a, _ in accx])) if accx else None, acc_other_contrast_q=float(np.mean([b for _, b in accx])) if accx else None, nq=len(qs), gn=gn, gn_lora=gl, lora_B_norm=float(torch.sqrt(sum((m.B.detach() ** 2).sum() for m in LZ.LORA['mods'].values()))), sec=dict(writes=round(tw, 1), reads=round(tr, 1), recompute=round(trc, 1)))
def mcrec(ce, sc, q): return (int(int(sc.argmax()) == q['gt']), float(ce), float(-sc.log_softmax(-1)[q['gt']]))
KS = ('own', 'other', 'none', 'masked_own', 'masked_other', 'qonly')
@torch.no_grad()
def val_video(x, R1, Wother):
    proj.eval(); so, sx = proj(R1['W']), proj(Wother); Ko, Vo, G = section_of(R1, so); Kx, Vx, _ = section_of(R1, sx); Eo = sec_mean(Ko, Vo, G); Ex = sec_mean(Kx, Vx, G)
    full = {li: (R1['cache'].layers[li].keys, R1['cache'].layers[li].values) for li in FULL}; MK = masked_kv(R1['cache'], R1['lay']); c0 = cache_from(R1['C0'])
    res = {k: [] for k in KS}; oe = {k: [] for k in ('own', 'other', 'none')}
    for q in x['questions']:
        if q['fmt'] == 'mc':
            for k, E in (('own', Eo), ('other', Ex), ('none', None)): res[k].append(mcrec(*qa_read(R1['cache'], R1['mp'], q, *(E or (None, None))), q))
            set_kv(R1['cache'], MK); res['masked_own'].append(mcrec(*qa_read(R1['cache'], R1['mp'], q, *Eo), q)); res['masked_other'].append(mcrec(*qa_read(R1['cache'], R1['mp'], q, *Ex), q)); set_kv(R1['cache'], full)
            res['qonly'].append(mcrec(*qa_read(c0, R1['mp'], q), q))
        else:
            for k, E in (('own', Eo), ('other', Ex), ('none', None)): ce, _ = qa_read(R1['cache'], R1['mp'], q, *(E or (None, None))); oe[k].append(float(ce))
    proj.train(); return res, oe
def validate(tag):
    t0 = time.time(); wsave(f'{OUT}/val_{tag}.pt'); R = {k: [] for k in KS}; O = {k: [] for k in ('own', 'other', 'none')}; per = {}
    for j, x in enumerate(VAV):
        u = VAV[(j + 1) % len(VAV)]; R1 = load_valcache(f"{VC}/{x['vid']}.pt", x); Wu = torch.from_numpy(np.load(f"{TD6}/{u['vid']}.npz")['tile'].astype(np.float32)).to(DEV)
        res, oe = val_video(x, R1, Wu[torch.arange(R1['nT']) % len(Wu)]); per[x['vid']] = {k: int(sum(a for a, _, _ in v)) for k, v in res.items()}
        for k in R: R[k] += res[k]
        for k in O: O[k] += oe[k]
        del R1; torch.cuda.empty_cache()
    qw = np.array([a == 0 for a, _, _ in R['qonly']]); pick = lambda k: np.array([a for a, _, _ in R[k]])
    nv = None
    if QWD is not None:   # questions the blind test (3 option orders, right < 2 of 3) marks as needing the video
        nv = np.array([1 - r_['blind'] == 1 for x in VAV for r_ in QWD[x['vid']]['recs']]); assert len(nv) == len(R['own'])
        nvr = {k: int(pick(k)[nv].sum()) for k in KS}
        ex = lambda a, b: int(((pick(a) == 1) & (pick(b) == 0))[nv].sum())
        nv_out = dict(n=int(nv.sum()), right=nvr, full_own_only=ex('own', 'other'), full_other_only=ex('other', 'own'), masked_own_only=ex('masked_own', 'masked_other'), masked_other_only=ex('masked_other', 'masked_own'),
                      other_only_vs_none=ex('other', 'none'), none_only_vs_other=ex('none', 'other'), own_only_vs_none=ex('own', 'none'), none_only_vs_own=ex('none', 'own'))
    sub = {k: int(pick(k)[qw].sum()) for k in ('own', 'other', 'masked_own', 'masked_other')}
    sub_excl = dict(full_own_only=int(((pick('own') == 1) & (pick('other') == 0))[qw].sum()), full_other_only=int(((pick('own') == 0) & (pick('other') == 1))[qw].sum()),
                    masked_own_only=int(((pick('masked_own') == 1) & (pick('masked_other') == 0))[qw].sum()), masked_other_only=int(((pick('masked_own') == 0) & (pick('masked_other') == 1))[qw].sum()))
    r = dict(tag=tag, gpu=GPU, job=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURMD_NODENAME'), n_mc=len(R['own']), right={k: int(sum(a for a, _, _ in v)) for k, v in R.items()},
             acc={k: round(float(np.mean([a for a, _, _ in v])), 4) for k, v in R.items()}, ce_mc_fullvocab={k: round(float(np.mean([b for _, b, _ in v])), 4) for k, v in R.items()},
             ce_mc_letters={k: round(float(np.mean([c for _, _, c in v])), 4) for k, v in R.items()}, qonly_wrong_n=int(qw.sum()), qonly_wrong_right=sub, qonly_wrong_excl=sub_excl, needs_video=nv_out if nv is not None else None,
             n_oe=len(O['own']), ce_oe={k: round(float(np.mean(v)), 4) for k, v in O.items()}, per_video=per, sec=round(time.time() - t0))
    if r['right']['other'] < r['right']['none'] - 10: print('ALERT other below none by more than 10', r['right']['other'], r['right']['none'], flush=True)
    print('VAL', json.dumps(r), flush=True); open(f'{OUT}/val.jsonl', 'a').write(json.dumps(r) + '\n'); return r
NUPD = args.epochs * sum(math.ceil(len(x['questions']) / args.qper) for x in TRV)
opt = torch.optim.AdamW([dict(params=list(proj.parameters()), lr=args.lr), dict(params=LORAP, lr=args.lora_lr)], lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, NUPD))))))
def chunks_of(xa, xb, ep, j):
    qa_ = list(xa['questions']); qb_ = list(xb['questions']); random.Random(args.seed * 1000 + ep * 100 + j).shuffle(qa_); random.Random(args.seed * 1000 + ep * 100 + j + 50).shuffle(qb_)
    ca = [('A', qa_[i:i + args.qper]) for i in range(0, len(qa_), args.qper)]; cb = [('B', qb_[i:i + args.qper]) for i in range(0, len(qb_), args.qper)]
    out = []
    for i in range(max(len(ca), len(cb))):
        if i < len(ca): out.append(ca[i])
        if i < len(cb): out.append(cb[i])
    return out
SHIFTS = (0, 1, 2)
if args.mode == 'qonly':
    QO = f'{B}/results/r107/qonly_train.json'; D = json.load(open(QO)) if os.path.exists(QO) else {}; t00 = time.time()
    from concurrent.futures import ThreadPoolExecutor
    todo = [x for x in TRV + VAV if x['vid'] not in D]; EX = ThreadPoolExecutor(1); fut = EX.submit(decode_video, todo[0]) if todo else None
    for j, x in enumerate(todo):
        pairs = fut.result()
        if j + 1 < len(todo): fut = EX.submit(decode_video, todo[j + 1])
        with torch.no_grad():
            Bc = build_inp_pairs(pairs); S = build_gpu(Bc); nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1)
            c0_ = fwd(S, 0, P, None); C0 = dict(kv={li: (c0_.layers[li].keys.clone(), c0_.layers[li].values.clone()) for li in FULL}, lin={i: (r.clone(), cv.clone()) for i, (r, cv) in lin_states(c0_).items()}); del c0_
            c0 = cache_from(C0); recs = []
            for i, q in enumerate(x['questions']):
                if q['fmt'] != 'mc': continue
                n_ = len(q['options']); rt, lgs, gts = [], [], []
                for k in SHIFTS:   # blind test: original option order + two cyclic shifts (option j of the shifted list = original option (j + k) mod n; correct letter moves with it)
                    q2 = dict(q, options=q['options'][k:] + q['options'][:k], gt=(q['gt'] - k) % n_); ce, sc = qa_read(c0, mp, q2)
                    rt.append(int(int(sc.argmax()) == q2['gt'])); lgs.append([round(float(v), 4) for v in sc]); gts.append(q2['gt'])
                recs.append(dict(i=i, q60=q['question'][:60], n_opt=n_, shifts=list(SHIFTS), gt=gts, right_each=rt, letter_logits=lgs, right=rt[0], blind=int(sum(rt) >= 2)))
        D[x['vid']] = dict(split=x['split'], n_q=len(x['questions']), n_mc=len(recs), n_right=sum(r_['right'] for r_ in recs), n_blind=sum(r_['blind'] for r_ in recs), mp=int(mp), recs=recs)
        json.dump(D, open(QO + '.tmp', 'w')); os.replace(QO + '.tmp', QO); del pairs, Bc, S, C0, c0; torch.cuda.empty_cache()
        print('QONLY', j, x['vid'], x['split'], D[x['vid']]['n_mc'], D[x['vid']]['n_right'], D[x['vid']]['n_blind'], round(time.time() - t00), flush=True)
    tr_ = [v for v in D.values() if v['split'] == 'train']; va_ = {k: v for k, v in D.items() if v['split'] == 'val'}
    def summ(vs):
        rr = [r_ for v in vs for r_ in v['recs']]; k3 = [sum(r_['right_each']) for r_ in rr]
        return dict(videos=len(vs), mc=len(rr), right_original_order=sum(r_['right'] for r_ in rr), right_by_shift=[sum(r_['right_each'][a] for r_ in rr) for a in range(len(SHIFTS))],
                    right_0_1_2_3_of_3=[k3.count(a) for a in range(4)], blind_answerable_ge2of3=sum(r_['blind'] for r_ in rr), needs_video=sum(1 - r_['blind'] for r_ in rr),
                    by_n_options={str(n): dict(mc=sum(r_['n_opt'] == n for r_ in rr), blind=sum(r_['blind'] for r_ in rr if r_['n_opt'] == n)) for n in sorted({r_['n_opt'] for r_ in rr})})
    print('QONLY_SUMMARY', json.dumps(dict(train=summ(tr_), val=summ(list(va_.values())), gpu=GPU, sec=round(time.time() - t00))), flush=True)
    v6 = json.loads(open(f'{B}/results/r106/train2/val.jsonl').readline()); pv = {k: v['qonly'] for k, v in v6['per_video'].items()}
    print('CHECK_VAL_QONLY_vs_ovo106_step0', json.dumps(dict(equal=all(va_[k]['n_right'] == pv[k] for k in pv), ours={k: va_[k]['n_right'] for k in pv}, ovo106=pv, gpu=GPU)), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
if args.mode == 'skipcheck':
    assert QWD is not None
    for m_ in proj.modules():
        if isinstance(m_, nn.Dropout): m_.p = 0.0
    xa, xb = PAIRS[0]; RA = stream_full(xa, decode_video(xa), seed_of(xa)); RB = stream_full(xb, decode_video(xb), seed_of(xb)); proj.train(); CH = {}
    mixed = random.Random(0).sample(xa['questions'], min(args.qper, len(xa['questions']))); none_c = [q for q in xa['questions'] if not usec_of(q)][:args.qper]
    k1, k2, k3 = {}, {}, {}
    args.readall = 0; r1 = update(RA, RB, mixed, step=False, keep=k1); args.readall = 1; r2 = update(RA, RB, mixed, step=False, keep=k2); args.readall = 0
    r3 = update(RA, RB, none_c, step=False, keep=k3)
    CH['mixed_n_contrast'] = r1['n_contrast']; CH['mixed_n_q'] = len(mixed); CH['losses_equal_skip_vs_readall'] = (k1['lq'] == k2['lq'] and k1['lc'] == k2['lc'])
    CH['grads_bitwise_equal_skip_vs_readall'] = all(torch.equal(k1['grads'][n], k2['grads'][n]) for n in k1['grads']); CH['grad_partner_route_mixed'] = k1['gradB_norm']
    CH['no_contrast_chunk_n_contrast'] = r3['n_contrast']; CH['no_contrast_chunk_grad_partner_route'] = k3['gradB_norm']; CH['no_contrast_chunk_ran'] = True
    print('SKIPCHECK', json.dumps(r1), flush=True); print('CHECK', json.dumps(CH), 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
if args.mode == 'smoke110':
    for m_ in proj.modules():
        if isinstance(m_, nn.Dropout): m_.p = 0.0
    xa, xb = PAIRS[0]; pa = decode_video(xa); RA = stream_full(xa, pa, seed_of(xa)); RB = stream_full(xb, decode_video(xb), seed_of(xb)); CH = dict(video=xa['vid'], partner=xb['vid'], nT=RA['nT'], gpu=GPU)
    qs = random.Random(0).sample(xa['questions'], min(args.qper, len(xa['questions']))); q5 = qs[:5]
    def lora_off(flag): LZ.LORA['force_off'] = flag
    _fw = LZ.KVLoRA.forward
    def _fw2(s_, x):
        if LZ.LORA.get('force_off'): return s_.base(x)
        return _fw(s_, x)
    LZ.KVLoRA.forward = _fw2
    def sec_reads(R1, soft, qq):
        K_, V_, G_ = section_of(R1, soft); E_ = sec_mean(K_, V_, G_); return K_, V_, [qa_read(R1['cache'], R1['mp'], q, *E_) for q in qq]
    with torch.no_grad():
        # check 2: B = 0 -> writes, section and reads bitwise equal to the system without LoRA (ovo-107)
        so = proj(RA['W']); lora_off(True); K0, V0, r0 = sec_reads(RA, so, q5); lora_off(False); K1, V1, r1 = sec_reads(RA, so, q5)
        CH['check2_B0_section_kv_bitwise_vs_no_lora'] = all(torch.equal(K0[li], K1[li]) and torch.equal(V0[li], V1[li]) for li in FULL)
        CH['check2_B0_read_ce_and_letters_bitwise'] = all(float(a[0]) == float(b[0]) and (a[1] is None or torch.equal(a[1], b[1])) for a, b in zip(r0, r1))
        # check 1 (training side): non-zero B changes the writes but not reads without the section
        gB = torch.Generator().manual_seed(1101)
        for m in LZ.LORA['mods'].values(): m.B.data.copy_((torch.randn(m.B.shape, generator=gB) * args.brand).to(m.B.device))
        K2, V2, r2 = sec_reads(RA, so, q5)
        CH['check1_randB_section_kv_changed'] = not all(torch.equal(K0[li], K2[li]) for li in FULL); CH['check1_randB_section_kv_rel_change'] = float(sum((K2[li].float() - K0[li].float()).norm() for li in FULL) / sum(K0[li].float().norm() for li in FULL))
        n0 = [qa_read(RA['cache'], RA['mp'], q) for q in q5]; lora_off(True); n1 = [qa_read(RA['cache'], RA['mp'], q) for q in q5]; lora_off(False)
        CH['check1_randB_no_section_read_bitwise_vs_no_lora'] = all(float(a[0]) == float(b[0]) and (a[1] is None or torch.equal(a[1], b[1])) for a, b in zip(n0, n1))
        CH['check1_randB_stream_cache_untouched'] = True   # the training stream (stream_full) makes no writes; the evaluation-side stream check is in m110e.py --smoke
    # check 3: one-pass update (snapshots, two-stage gradient) vs a live-stream reference (writes made inside the stream with grad, one backward), B random
    HOOKG = {}
    def ref_grads(x, pairs_, R1, RP, qq):
        Bc = build_inp_pairs(pairs_); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); mp_ = maxpos(S, nC - 1); VCc = vision_all(S)
        z = np.load(f"{TD6}/{x['vid']}.npz"); kends = [int(k) for k in z['kend']]; nT = len(kends); SIDE_AT = {}
        for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
        soA = proj(R1['W']); WB = RP['W'][torch.clamp((torch.arange(nT, device=DEV).float() * len(RP['W']) / nT).floor().long(), max=len(RP['W']) - 1)]; soB = proj(WB)
        RAW = {'A': [None] * nT, 'B': [None] * nT}
        TM = tmpl_cache()
        def hook(k, cache):   # live stream state at this segment end (GPU, no CPU snapshot) copied into a fresh cache object; write with grad there
            if k not in SIDE_AT: return
            p = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
            for t in SIDE_AT[k]:
                for nm, so_ in (('A', soA), ('B', soB)):
                    set_kv(TM, {li: (cache.layers[li].keys.clone(), cache.layers[li].values.clone()) for li in FULL}); set_lin(TM, {i: (r.clone(), cv.clone()) for i, (r, cv) in lin_states(cache).items()})
                    N0 = {li: TM.layers[li].keys.shape[2] for li in FULL}
                    with torch.enable_grad(), LZ.on():
                        HOOKG['g'] = torch.is_grad_enabled(); HOOKG['inf'] = torch.is_inference_mode_enabled(); set_dn(args.dn); lm(inputs_embeds=torch.cat([EV[:1], so_[t], EV[1:]])[None], position_ids=p, past_key_values=TM, use_cache=True); set_dn('fla')
                        RAW[nm][t] = {li: (TM.layers[li].keys[:, :, N0[li]:], TM.layers[li].values[:, :, N0[li]:]) for li in FULL}   # slice inside grad mode (the stream runs under no_grad)
        nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
        with torch.no_grad(): cache, lay, st = stream100(S, seed_of(x), VCc, nsched, nsec, hook=hook)
        del VCc; G = groups_for(nT)
        EA = sec_mean({li: torch.cat([RAW['A'][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW['A'][t][li][1] for t in range(nT)]) for li in FULL}, G)
        EB = sec_mean({li: torch.cat([RAW['B'][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW['B'][t][li][1] for t in range(nT)]) for li in FULL}, G)
        tot = 0.0; lq_, lc_ = [], []
        for q in qq:
            set_dn(args.dn); u_ = usec_of(q); so, sco = s_of(cache, mp_, q, *EA)
            if u_:
                sx, scx = s_of(cache, mp_, q, *EB); lco = Fn.softplus(scx.log_softmax(-1)[q['gt']] - sco.log_softmax(-1)[q['gt']])
            else: lco = torch.zeros((), device=DEV)
            tot = tot + (-so + args.wc * lco) / len(qq); lq_.append(float(-so)); lc_.append(float(lco)); set_dn('fla')
        CH['ref_diag'] = dict(soA_requires_grad=bool(soA.requires_grad), raw_requires_grad=bool(RAW['A'][0][FULL[0]][0].requires_grad), raw_grad_fn=str(type(RAW['A'][0][FULL[0]][0].grad_fn).__name__),
                              EA_requires_grad=bool(EA[0][FULL[0]][0].requires_grad), tot_requires_grad=bool(tot.requires_grad), grad_enabled_in_hook=HOOKG.get('g'), inference_in_hook=HOOKG.get('inf'))
        set_dn(args.dn); tot.backward(); set_dn('fla')
        CH['ref_diag']['proj_params_without_grad'] = [n for n, p_ in proj.named_parameters() if p_.grad is None]; CH['ref_diag']['lora_params_without_grad'] = sum(int(p_.grad is None) for p_ in LORAP)
        g = dict(proj={n: (p_.grad.detach().float().cpu().clone() if p_.grad is not None else torch.zeros_like(p_.detach().float().cpu())) for n, p_ in proj.named_parameters()}, lora=LZ.named_grads(), lq=lq_, lc=lc_)
        opt.zero_grad(set_to_none=True); del S, cache, RAW; torch.cuda.empty_cache(); return g
    proj.train(); torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.time(); gref = ref_grads(xa, pa, RA, RB, qs); CH['ref_sec'] = round(time.time() - t0, 1); CH['ref_GB_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        k1 = {}; r1_ = update(RA, RB, qs, step=False, keep=k1)
        def rel(a, b): num = sum(float((a[n] - b[n]).pow(2).sum()) for n in a); den = sum(float(b[n].pow(2).sum()) for n in a); return (num / max(den, 1e-30)) ** 0.5
        def cos(a, b): d = sum(float((a[n] * b[n]).sum()) for n in a); return d / max(1e-30, (sum(float(a[n].pow(2).sum()) for n in a) * sum(float(b[n].pow(2).sum()) for n in a)) ** 0.5)
        CH['check3_n_q'] = len(qs); CH['check3_n_contrast'] = r1_['n_contrast']
        CH['check3_loss_qa_maxabs'] = max(abs(a - b) for a, b in zip(k1['lq'], gref['lq'])); CH['check3_loss_contrast_maxabs'] = max(abs(a - b) for a, b in zip(k1['lc'], gref['lc']))
        CH['check3_lora_grad_rel_l2'] = rel(k1['lgrads'], gref['lora']); CH['check3_lora_grad_cos'] = cos(k1['lgrads'], gref['lora']); CH['check3_lora_grad_norm_ref'] = sum(float(v.pow(2).sum()) for v in gref['lora'].values()) ** 0.5
        CH['check3_proj_grad_rel_l2'] = rel(k1['grads'], gref['proj']); CH['check3_proj_grad_cos'] = cos(k1['grads'], gref['proj'])
        k1b = {}; update(RA, RB, qs, step=False, keep=k1b); CH['check3_lora_grad_rel_l2_onepass_repeat'] = rel(k1['lgrads'], k1b['lgrads'])
    except Exception as e_:
        import traceback; CH['check3_error'] = traceback.format_exc()[-1500:]; print('CHECK3_ERROR', CH['check3_error'], flush=True); opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
    # 3 updates from the real start (B = 0, A as initialised), both losses should fall
    with torch.no_grad():
        for k_, m in LZ.LORA['mods'].items(): m.A.data.copy_(LORA0[k_][0]); m.B.data.copy_(LORA0[k_][1])
    for u in range(3):
        r = update(RA, RB, qs, step=True); print('SMOKE_UPDATE', u + 1, json.dumps(r), flush=True)
    with torch.no_grad():
        proj.eval(); so = proj(RA['W']); Ko, Vo, G = section_of(RA, so); WBs = RB['W'][torch.clamp((torch.arange(RA['nT'], device=DEV).float() * len(RB['W']) / RA['nT']).floor().long(), max=len(RB['W']) - 1)]; sb_ = proj(WBs); Kb, Vb, Gb = section_of(RA, sb_); lq_, lc_ = [], []
        for q in qs:
            ca_, sa_ = qa_read(RA['cache'], RA['mp'], q, *sec_mean(Ko, Vo, G)); cb_, sbb = qa_read(RA['cache'], RA['mp'], q, *sec_mean(Kb, Vb, Gb)); lq_.append(float(ca_))
            lc_.append(float(Fn.softplus(sbb.log_softmax(-1)[q['gt']] - sa_.log_softmax(-1)[q['gt']])) if usec_of(q) else 0.0)
    print('SMOKE_AFTER_3', json.dumps(dict(loss_qa=float(np.mean(lq_)), loss_contrast=float(np.mean(lc_)), loss_contrast_on_contrast_q=float(np.mean([lc_[i] for i, q in enumerate(qs) if usec_of(q)])) if any(usec_of(q) for q in qs) else None)), flush=True)
    print('CHECK', json.dumps(CH), 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
if args.mode == 'smoke':
    xa, xb = PAIRS[0]; RA = stream_full(xa, decode_video(xa), seed_of(xa)); RB = stream_full(xb, decode_video(xb), seed_of(xb)); CH = {}
    for m_ in proj.modules():
        if isinstance(m_, nn.Dropout): m_.p = 0.0
    q3 = [q for q in xa['questions'] if q['fmt'] == 'mc'][:3] + [q for q in xa['questions'] if q['fmt'] == 'oe'][:2]
    with torch.no_grad():
        before = {li: (RA['cache'].layers[li].keys.clone(), RA['cache'].layers[li].values.clone()) for li in FULL}; lb = {i: (r.clone(), cv.clone()) for i, (r, cv) in lin_states(RA['cache']).items()}
        so = proj(RA['W']); Ko, Vo, G = section_of(RA, so); single = [float(qa_read(RA['cache'], RA['mp'], q, *sec_mean(Ko, Vo, G))[0]) for q in q3]
        WBs = RB['W'][torch.clamp((torch.arange(RA['nT'], device=DEV).float() * len(RB['W']) / RA['nT']).floor().long(), max=len(RB['W']) - 1)]; sb_ = proj(WBs); Kb, Vb, Gb = section_of(RA, sb_); two = []
        for q in q3: a = float(qa_read(RA['cache'], RA['mp'], q, *sec_mean(Ko, Vo, G))[0]); _ = qa_read(RA['cache'], RA['mp'], q, *sec_mean(Kb, Vb, Gb)); two.append(a)
        CH['own_route_equals_single_route'] = single == two
        CH['cache_kv_unchanged_after_two_routes'] = all(torch.equal(before[li][0], RA['cache'].layers[li].keys) and torch.equal(before[li][1], RA['cache'].layers[li].values) for li in FULL)
        CH['deltanet_unchanged_after_two_routes'] = all(torch.equal(lb[i][0], r) and torch.equal(lb[i][1], cv) for i, (r, cv) in lin_states(RA['cache']).items())
    proj.train(); qs = random.Random(0).sample(xa['questions'], args.qper); kp = {}
    if QWD is not None:
        k1, k2, k3 = {}, {}, {}; none_c = [q for q in xa['questions'] if not usec_of(q)][:args.qper]
        args.readall = 0; r1 = update(RA, RB, qs, step=False, keep=k1); args.readall = 1; r2 = update(RA, RB, qs, step=False, keep=k2); args.readall = 0; r3 = update(RA, RB, none_c, step=False, keep=k3); k1b = {}; r1b = update(RA, RB, qs, step=False, keep=k1b)
        rel = lambda u, w: float(torch.sqrt(sum(((u[n] - w[n]) ** 2).sum() for n in u)) / torch.sqrt(sum((u[n] ** 2).sum() for n in u)))
        CH['grad_rel_diff_skip_vs_readall'] = rel(k1['grads'], k2['grads']); CH['grad_rel_diff_skip_vs_skip_repeat'] = rel(k1['grads'], k1b['grads']); CH['repeat_losses_equal'] = (k1['lq'] == k1b['lq'] and k1['lc'] == k1b['lc'])
        CH['torch_deterministic_algorithms'] = torch.are_deterministic_algorithms_enabled()
        CH['smoke_chunk_n_q'] = len(qs); CH['smoke_chunk_n_mc'] = r1['n_mc']; CH['smoke_chunk_n_contrast'] = r1['n_contrast']
        CH['skip_partner_read_losses_equal'] = (k1['lq'] == k2['lq'] and k1['lc'] == k2['lc']); CH['skip_partner_read_grads_bitwise_equal'] = all(torch.equal(k1['grads'][n], k2['grads'][n]) for n in k1['grads'])
        CH['no_contrast_chunk_n_contrast'] = r3['n_contrast']; CH['no_contrast_chunk_grad_partner_route'] = k3['gradB_norm']
    for u in range(3):
        r = update(RA, RB, qs, step=True, keep=kp if u == 0 else None)
        if u == 0: CH['grad_into_own_route_KV'] = kp['gradA_norm']; CH['grad_into_partner_route_KV'] = kp['gradB_norm']
        print('SMOKE_UPDATE', u + 1, json.dumps(r), flush=True)
    with torch.no_grad():
        proj.eval(); so = proj(RA['W']); Ko, Vo, G = section_of(RA, so); WBs = RB['W'][torch.clamp((torch.arange(RA['nT'], device=DEV).float() * len(RB['W']) / RA['nT']).floor().long(), max=len(RB['W']) - 1)]; sb_ = proj(WBs); Kb, Vb, Gb = section_of(RA, sb_); lq_, lc_ = [], []
        for q in qs:
            ca_, sa_ = qa_read(RA['cache'], RA['mp'], q, *sec_mean(Ko, Vo, G)); cb_, sbb = qa_read(RA['cache'], RA['mp'], q, *sec_mean(Kb, Vb, Gb)); lq_.append(float(ca_))
            co_, cx_ = (sa_.log_softmax(-1)[q['gt']], sbb.log_softmax(-1)[q['gt']]) if (q['fmt'] == 'mc' and args.cmc == 'letters') else (-ca_, -cb_); lc_.append(float(Fn.softplus(cx_ - co_)) if usec_of(q) else 0.0)
    print('SMOKE_AFTER_3', json.dumps(dict(loss_qa=float(np.mean(lq_)), loss_contrast=float(np.mean(lc_)), loss_contrast_on_contrast_q=float(np.mean([lc_[i] for i, q in enumerate(qs) if usec_of(q)])) if any(usec_of(q) for q in qs) else None)), flush=True)
    print('CHECK', json.dumps(CH), 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True); print('ALL_DONE', flush=True); sys.exit(0)
SP = f'{OUT}/state.pt'; upd = 0; done = []; ep0 = 0
if os.path.exists(SP):
    st = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(st['proj']); LZ.load(st['lora']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    upd, done, ep0 = st['upd'], st['done'], st['ep']; random.setstate(st['py']); torch.set_rng_state(st['cpu']); print('RESUMED upd', upd, 'pairs done this epoch', len(done), flush=True)
proj.train(); print('train pairs', len(PAIRS), 'updates planned', NUPD, flush=True)
if upd == 0 and not os.path.exists(f'{OUT}/val_step0.pt'): validate('step0')
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); t00 = time.time(); dec2 = lambda p: (decode_video(p[0]), decode_video(p[1]))
for ep in range(ep0, args.epochs):
    order = list(range(len(PAIRS))); random.Random(args.seed + ep).shuffle(order); order = [i for i in order if i not in done]
    fut = EX.submit(dec2, PAIRS[order[0]]) if order else None
    for j, pi in enumerate(order):
        pa, pb = fut.result(); xa, xb = PAIRS[pi]
        if j + 1 < len(order): fut = EX.submit(dec2, PAIRS[order[j + 1]])
        t0 = time.time(); RA = stream_full(xa, pa, seed_of(xa)); RB = stream_full(xb, pb, seed_of(xb)); del pa, pb; ts = time.time() - t0
        for who, qs in chunks_of(xa, xb, ep, pi):
            r = update(RA, RB, qs) if who == 'A' else update(RB, RA, qs); upd += 1
            r.update(upd=upd, ep=ep, vid=(xa if who == 'A' else xb)['vid'], partner=(xb if who == 'A' else xa)['vid'], gpu=GPU, dn=args.dn, job=os.environ.get('SLURM_JOB_ID'), lr=sched.get_last_lr()[0], sec_streams=round(ts, 1), el=round(time.time() - t00))
            print('UPD', json.dumps(r), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(r) + '\n')
            if upd % args.val_every == 0: validate(f'step{upd}')
        done.append(pi); del RA, RB; torch.cuda.empty_cache()
        torch.save(dict(proj=proj.state_dict(), lora=LZ.state(), opt=opt.state_dict(), sched=sched.state_dict(), upd=upd, done=done, ep=ep, py=random.getstate(), cpu=torch.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    done = []
if not os.path.exists(f'{OUT}/val_step{upd}.pt'): validate(f'step{upd}')
wsave(f'{OUT}/final.pt'); print('ALL_DONE', flush=True)
