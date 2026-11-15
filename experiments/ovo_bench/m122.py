"""ovo-122: does single-segment answering improve with more training questions? Offline single-segment setting, loss, batch 16, 1,000 updates,
learning rates and seeds of ovo-118 (m118.py, used unchanged as a library through the snapshot results/r122/m118_snapshot.py; question right after
the segment, no random distance). Training-question subsets 25 / 50 / 100 % of the 2,221 questions, nested, drawn by VIDEO: one fixed permutation
(seed 122) of all videos of the ovo-118 pool (692 videos, 606 of them with questions); the 25 % (50 %) subset = the shortest prefix of that
permutation whose videos hold >= 25 % (50 %) of the questions; a subset uses only its videos' questions AND only its videos' segments as the
other-video negatives. 100 % = the ovo-118 data exactly (same order, option orders and negatives: m118.batch, seed 118).
Arms: L = projector frozen at results/r104/warm/final.pt, K/V LoRA only (= m118.train('L'), called unchanged; 100 % is a rerun of ovo-118 arm L).
PC = projector + K/V LoRA trained together (m118's projector+LoRA settings: projector lr 3e-4, warm-up 20, train mode with dropout 0.1; LoRA lr 1e-4,
warm-up 10; cosine to 0.1x; clip 1.0) PLUS the stage-1 description loss in every update: one batch of 16 Vript training segments, the same items,
order (seed 104) and targets as m104h.py (m104lib.target_ids, <= 200 tokens), mean token cross-entropy of the description read from that single
segment's 10 K/V entries, weight 1.0. The segment is written with the LoRA on (as the system writes it; m104h had no LoRA) and the 16 description
forwards are batched (m118.writeX + the batched read of m118.readX), not one by one as in m104h; a check compares the batched value with the
one-by-one reference (m104lib.desc_ce + m117 write1).
Validation monitor every 100 updates (m118.validate: 209 questions, original option order, one read at a time) with a checkpoint
results/r122/<arm>_<pct>/val_step<N>.pt each time. Evaluation at the final update in the same job, one read at a time (m118.eval_single):
LVBench 314 and validation 209 (own evidence at the front, question right after / other video's segment(s); 4 option orders), the ovo-118 caption
check (m118.cap_eval), and 200 fixed training questions of the 25 % subset (in every subset because the subsets are nested; original order; own /
another training video's segment / question only) for the training-vs-validation gap. The question-only read does not depend on the trained
weights; it is computed in the job started with --none 1 only (and always for the 200 training questions)."""
import os, sys, json, shutil, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--arm', default='L'); ap1.add_argument('--pct', type=int, default=100); ap1.add_argument('--steps', type=int, default=1000)
ap1.add_argument('--none', type=int, default=0); ap1.add_argument('--ckpt', default=''); ap1.add_argument('--tag', default=''); ap1.add_argument('--wdesc', type=float, default=1.0); ap1.add_argument('--esets', default='lvb,val,trainq,cap'); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r122'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m118.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r122', '--steps', str(AD.steps)]; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
import collections
NODE = os.environ.get('SLURMD_NODENAME', '')
def subsets(TR, STW):
    qn = collections.Counter(o['stem'] for o in TR); perm = sorted(set(STW) | set(qn)); random.Random(122).shuffle(perm); N = len(TR); cum = 0; cut = {}
    for i, s in enumerate(perm):
        cum += qn.get(s, 0)
        for pc in (25, 50):
            if pc not in cut and cum >= N * pc / 100: cut[pc] = i + 1
    cut[100] = len(perm); out = {}
    for pc in (25, 50, 100):
        S = set(perm[:cut[pc]]); T = [o for o in TR if o['stem'] in S]; W = {s: STW[s] for s in sorted(STW) if s in S}
        out[pc] = dict(TR=T, STW=W, info=dict(pct=pc, questions=len(T), question_videos=len({o['stem'] for o in T}), pool_videos=len(W), pool_segments=int(sum(len(v) for v in W.values())),
                                             n_ev=dict(sorted(collections.Counter(len(o['Wo']) for o in T).items())), share_of_questions=round(len(T) / N, 4)))
    return out
def trainq_items(S, n=200):
    T = S['TR']; pick = sorted(random.Random(122).sample(range(len(T)), min(n, len(T)))); STEMS = sorted(S['STW']); out = []
    for i in pick:
        it = T[i]; rng = random.Random(122 * 1000003 + i); ns = len(it['Wo'])
        while True:
            st2 = rng.choice(STEMS)
            if st2 != it['stem']: break
        W2 = S['STW'][st2]; s0 = rng.randrange(len(W2)); Wx = W2[[(s0 + t) % len(W2) for t in range(ns)]]
        out.append(dict(set='val', id=it['id'], x=it['x'], n_opt=it['n'], gt=int(it['gt']), segs=list(range(ns)), Wo=it['Wo'], Wx=Wx, stem=it['stem']))
    return out
def desc_items():
    """= m104h.py items('train') and its order (seed 104)."""
    ST_ = [o for o in load_streams() if os.path.exists(f"{TD4}/{o['stream']}.npz")]; X = []
    for o in ST_:
        if o['split'] != 'train': continue
        z = np.load(f"{TD4}/{o['stream']}.npz"); W = z['tile'].astype(np.float32)
        for t in range(len(W)):
            tg = target_ids(o, [t])
            if len(tg) > 8: X.append((o['stream'], t, W[t], tg))
    order = list(range(len(X))); random.Random(104).shuffle(order); return X, order
def descB(samples, proj, lora=True):
    """batched description cross-entropy (one value per sample): each segment written at slot 0 (LoRA on), description prompt + target read from
    position QMP + GWS + 1 with only that segment's 10 K/V entries (= m104lib.desc_ce(c0, QMP + GWS, tg, E) per sample)."""
    b = len(samples); soft = proj(torch.from_numpy(np.stack([s[2] for s in samples])).to(DEV)); K = writeX(soft, [0] * b, lora)
    idl = [DP + s[3][:-1] for s in samples]; L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, K); _m9.TRN['on'] = True; _m9.TRN['bias'] = {}; _m9.TRN['calls'] = 0
    try:
        p = (QMP + GWS + 1 + torch.arange(L, device=DEV)).view(1, 1, -1).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert _m9.TRN['calls'] == NL8, _m9.TRN['calls']
    finally: _m9.TRN['on'] = False; _m9.TRN['bias'] = {}
    return torch.stack([F2.cross_entropy(model.lm_head(H[i, len(DP) - 1:len(t)]).float(), torch.tensor(samples[i][3], device=DEV)) for i, t in enumerate(idl)])
def desc_check(samples, proj):
    was = proj.training; proj.eval()
    with torch.no_grad():
        a = descB(samples, proj).float().cpu().numpy(); ref = []
        for s in samples:
            so = proj(torch.from_numpy(s[2])[None].to(DEV))[0]; reset(c0); ref.append(float(desc_ce(c0, QMP + GWS, s[3], write1(so, 0, True), {})))
        reset(c0)
    g = descB(samples, proj).detach().float().cpu().numpy(); proj.train(was); ref = np.array(ref)
    return dict(n=len(samples), desc_ce_batched_mean=float(a.mean()), desc_ce_one_by_one_mean=float(ref.mean()), batched_vs_one_by_one_maxdiff=float(np.abs(a - ref).max()), batched_grad_vs_nograd_maxdiff=float(np.abs(a - g).max()), target_tokens_mean=float(np.mean([len(s[3]) for s in samples])))
def train_pc(nsteps, OUTD, TR, STW, DTR, dorder, smoke=False):
    os.makedirs(OUTD, exist_ok=True); proj = copy.deepcopy(PROJ['P1']); lora_reinit()
    for p in proj.parameters(): p.requires_grad_(True)
    proj.train(True); LP = LZ.params(); LA = [m.A for m in LZ.LORA['mods'].values()]; LB = [m.B for m in LZ.LORA['mods'].values()]; PP = list(proj.parameters())
    opt = torch.optim.AdamW([dict(params=PP, lr=A.lr_proj, weight_decay=0.01), dict(params=LP, lr=A.lr_lora, weight_decay=0.01)])
    cosf = lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, A.steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: min(1.0, (s + 1) / 20) * cosf(s), lambda s: min(1.0, (s + 1) / 10) * cosf(s)])
    order = make_order(len(TR), A.steps, A.bs, A.seed); SP = f'{OUTD}/state.pt'; start = 0
    def ck(step): return dict(arm='PC', step=step, lora=LZ.state(), VIS_RMS=float(proj.scale), proj={k: v.detach().float().cpu() for k, v in proj.state_dict().items()})
    if os.path.exists(SP) and not smoke:
        st = torch.load(SP, map_location='cpu', weights_only=False); LZ.load(st['lora']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); proj.load_state_dict(st['proj']); start = st['step']; print('RESUMED at step', start, flush=True)
    if start == 0:
        CH = dict(arm='PC', job=JOB, node=NODE, gpu=GPU, **desc_check([DTR[dorder[b % len(dorder)]] for b in range(A.bs)], proj)); print('CHECK', json.dumps(CH), flush=True)
        if not smoke: json.dump(CH, open(f'{OUTD}/checks.json', 'w'), indent=1); validate(0, proj, OUTD); torch.save(ck(0), f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); rows = batch(step, TR, STW, order, A.bs); m = dict(ce=0.0, kl=0.0, own=0, other=0, none=0)
        for idx, own, oth, non in fwd('val', rows, proj):
            l = 0.0
            for j, r in enumerate(idx):
                n, gt = rows[r]['n'], rows[r]['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1)
                ce = -lo[gt]; kl = (ln_.exp() * (ln_ - lx)).sum(); l = l + ce + A.wkl * kl
                m['ce'] += float(ce); m['kl'] += float(kl); m['own'] += int(int(lo.argmax()) == gt); m['other'] += int(int(lx.argmax()) == gt); m['none'] += int(int(ln_.argmax()) == gt)
            (l / len(rows)).backward()
        gq = dict(gP_qa=gnorm(PP), gB_qa=gnorm(LB)); t2 = time.time()
        ld = descB([DTR[dorder[(step * A.bs + b) % len(dorder)]] for b in range(A.bs)], proj).mean(); (AD.wdesc * ld).backward()
        g = dict(gA=gnorm(LA), gB=gnorm(LB), gP=gnorm(PP)); torch.nn.utils.clip_grad_norm_(PP + LP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, arm='PC', ce=round(m['ce'] / A.bs, 4), kl=round(m['kl'] / A.bs, 5), desc=round(float(ld), 4), own=m['own'], other=m['other'], none=m['none'], **{k: round(v, 4) for k, v in {**gq, **g}.items()},
                 lr=[round(x, 7) for x in sched.get_last_lr()], sec=round(time.time() - t1, 2), sec_desc=round(time.time() - t2, 2), job=JOB, gpu=GPU)
        acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm='PC', step=step + 1, ce=round(float(np.mean([x['ce'] for x in w])), 4), kl=round(float(np.mean([x['kl'] for x in w])), 5), desc=round(float(np.mean([x['desc'] for x in w])), 4),
                  acc_own=round(sum(x['own'] for x in w) / (len(w) * A.bs), 3), acc_other=round(sum(x['other'] for x in w) / (len(w) * A.bs), 3), acc_qonly=round(sum(x['none'] for x in w) / (len(w) * A.bs), 3), gP_qa=r['gP_qa'], gP=r['gP'], gB=r['gB'],
                  sec_step=round(float(np.mean([x['sec'] for x in w])), 2), sec_desc=round(float(np.mean([x['sec_desc'] for x in w])), 2), el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % A.val_every == 0 and not smoke:
            validate(step + 1, proj, OUTD); torch.save(ck(step + 1), f'{OUTD}/val_step{step + 1}.pt'); torch.save(dict(ck(step + 1), opt=opt.state_dict(), sched=sched.state_dict()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    return proj, ck(nsteps)
@torch.no_grad()
def eval122(tag, proj, none, TQ):
    proj.eval()
    for S_, items in (('lvb', LVBI), ('val', VALI), ('trainq', TQ)):
        fo = f'{OD}/eval/{tag}_{S_}.jsonl'
        if os.path.exists(fo) or S_ not in AD.esets.split(','): continue
        t0 = time.time(); out = []
        for it in items:
            LG = eval_single(it, proj, allk=(S_ != 'trainq'), none=bool(none) or S_ == 'trainq')
            out.append(qrow(it, LG) if S_ != 'trainq' else dict(kind='q', set='trainq', id=it['id'], stem=it['stem'], gt=int(it['gt']), n_opt=int(it['n_opt']), n_segs=len(it['segs']), lg=LG))
            if len(out) % 100 == 0: print('Q', tag, S_, len(out), round(time.time() - t0, 1), flush=True)
        with open(fo + '.tmp', 'w') as f:
            for r in out: f.write(json.dumps(r) + '\n')
            f.write(json.dumps(dict(kind='meta', tag=tag, set=S_, n=len(out), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, none=int(bool(none) or S_ == 'trainq'))) + '\n')
        os.replace(fo + '.tmp', fo); print('EVAL', tag, S_, len(out), round(time.time() - t0, 1), flush=True)
    if 'cap' in AD.esets.split(','): cap_eval(tag, proj)
TR, STW, info = train_items(); SUB = subsets(TR, STW); TQ = trainq_items(SUB[25]); print('DATA', json.dumps(info), flush=True); print('SUBSETS', json.dumps({pc: SUB[pc]['info'] for pc in SUB}), 'trainq', len(TQ), flush=True)
if AD.mode == 'smoke':
    json.dump(dict(all=info, subsets={pc: SUB[pc]['info'] for pc in SUB}, trainq=len(TQ), trainq_ids=[it['id'] for it in TQ]), open(f'{OD}/subsets.json', 'w'), indent=1)
    assert {o['id'] for o in SUB[25]['TR']} <= {o['id'] for o in SUB[50]['TR']} <= {o['id'] for o in SUB[100]['TR']} and len(SUB[100]['TR']) == len(TR) and sorted(SUB[100]['STW']) == sorted(STW)
    t1 = time.time(); DTR, dorder = desc_items(); print('DESC items', len(DTR), 'sec', round(time.time() - t1, 1), flush=True)
    t1 = time.time(); pj, _ = train_pc(6, f'{OD}/smoke_PC', SUB[25]['TR'], SUB[25]['STW'], DTR, dorder, smoke=True); print('SMOKE pc 6 updates sec', round(time.time() - t1, 1), 'proj moved', float(max((p.detach() - q.detach()).abs().max() for p, q in zip(pj.parameters(), PROJ['P1'].parameters()))), flush=True)
    r5 = validate(6, pj, None, VALI[:20]); pj.eval(); t1 = time.time(); a = [eval_single(it, pj, allk=True, none=False) for it in LVBI[::40][:8]]; tl = (time.time() - t1) / 8; t1 = time.time(); b = [eval_single(it, pj, allk=False, none=True) for it in TQ[:8]]; tq = (time.time() - t1) / 8
    print('SMOKE', json.dumps(dict(sec_per_lvb_q=round(tl, 2), sec_per_trainq=round(tq, 2), keys=sorted(a[0]), trainq_keys=sorted(b[0]), desc_items=len(DTR), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
elif AD.mode == 'train':
    S = SUB[AD.pct]; NAME = f'{AD.arm}_{AD.pct}'; ODR = f'{OD}/{NAME}'; json.dump(dict(all=info, subset=S['info'], trainq_ids=[it['id'] for it in TQ]), open(f'{OD}/data_info_{NAME}.json', 'w'))
    if AD.arm == 'L': proj = train('L', AD.steps, ODR, S['TR'], S['STW']); st = dict(arm='L', step=AD.steps, lora=LZ.state(), VIS_RMS=float(proj.scale))
    else: DTR, dorder = desc_items(); print('DESC items', len(DTR), flush=True); proj, st = train_pc(AD.steps, ODR, S['TR'], S['STW'], DTR, dorder)
    torch.save(dict(st, pct=AD.pct), f'{ODR}/final.pt'); print('TRAIN_DONE', NAME, flush=True); eval122(NAME, proj, AD.none, TQ)
elif AD.mode == 'evalck':
    for ck_, tg_ in zip(AD.ckpt.split(','), AD.tag.split(',')): eval122(tg_, load_ck(ck_), AD.none, TQ)      # several checkpoints in one job (added after the main jobs were submitted)
print('ALL_DONE122', flush=True)
