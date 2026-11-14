"""ovo-119 additional arms (added AFTER the pre-stated reading was frozen; lead 2026-11-15): GQS, GQA, GQSA. Same write side, data, data order,
option orders, other-stream draws, updates, learning rates and evaluation as arm GQ of m119.py (used as a library, --mode lib, unchanged).
 --swapneg 1 (GQS, GQSA): the negative of each question is, with probability 0.5 (separate random stream, so the GQ draws are unchanged), the
   OWN stream's section with the evidence segment(s) replaced by the other stream's segments at the same slots; otherwise the other stream's
   section as in GQ. Target for both = the frozen question-only distribution at the same position (KL, weight 1.0).
 --watt 0.5 (GQA, GQSA): attention term on the own-stream read: at the last prompt token (where the letter is read), in each of the 6
   full-attention layers and each of the 8 query heads, a = path-2 attention mass on the evidence segment(s)' entries; term = watt * mean over
   layers and heads of -log(a + 1e-6), averaged over the eligible questions of the batch. Its gradient is applied to the query LoRA only
   (torch.autograd.grad w.r.t. the query-LoRA parameters), not to the gates.
Questions whose evidence covers all segments are skipped for the attention term and for the swapped negative.
Logged every update: evidence-attention share relative to uniform (mean over layers and heads) on the batch; validation monitor logs the same
on the 209 validation questions (original order, own-stream read)."""
import os, sys, json, argparse
apb = argparse.ArgumentParser(); apb.add_argument('--mode', default='train'); apb.add_argument('--arm', default='GQS'); apb.add_argument('--swapneg', type=int, default=0); apb.add_argument('--watt', type=float, default=0.0)
apb.add_argument('--ckpt', default=''); apb.add_argument('--set', default='lvb'); apb.add_argument('--smoke', type=int, default=0); AB = apb.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m119.py', '--mode', 'lib']; __file__ = f'{HERE}/m119.py'
exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())
R9b = dict(cap=None, last=None); _prev9b = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]      # = m119.attn119
def attn119b(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (_m9.TRN['on'] and li in FULL and R9['on'] and R9b['cap'] is not None): return _prev9b(module, query, key, value, attention_mask, **kw)
    b, Hq, nq, d = query.shape; Hk = key.shape[1]; rep = Hq // Hk; nc = key.shape[2] - nq; sc_ = kw.get('scaling', getattr(module, 'scaling', None)); nb = R9['nb']; a0 = nc - nb     # same computation as m119.attn119's gated branch
    k1 = torch.cat([key[:, :, :a0], key[:, :, nc:]], 2); v1 = torch.cat([value[:, :, :a0], value[:, :, nc:]], 2); o1, _ = _prev9(module, query, k1, v1, attention_mask, **kw)
    q2 = q2_of(module, li, query) if R9['qlora'] else query
    s = torch.matmul(q2.reshape(b, Hk, rep, nq, d), key[:, :, a0:nc][:, :, None].transpose(-1, -2)).float() * sc_
    if R9['pad'] is not None: s = s.masked_fill(R9['pad'][:, None, None, None, :], float('-inf'))
    p = torch.softmax(s, -1); R9b['cap'][li] = p.reshape(b, Hq, nq, nb)[torch.arange(b, device=p.device), :, R9b['last']]      # (b, Hq, nb), with grad
    o2 = torch.matmul(p.to(value.dtype), value[:, :, a0:nc][:, :, None]).reshape(b, Hq, nq, d).transpose(1, 2)
    return o1 + (GP[FULL.index(li)].view(1, 1, Hq, 1) * o2.float()).to(o1.dtype), None
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn119b
def rows_b(step, items, order, bs, byid):
    rows = batch9(step, items, order, bs); rng2 = random.Random(A9.seed * 7919 + step)
    for R in rows:
        it = byid[R['id']]; R['ev'] = it['ev']; R['full'] = len(it['ev']) >= it['nT']; u = rng2.random(); R['neg'] = 'swap' if (AB.swapneg and not R['full'] and u < 0.5) else 'other'
    return rows
def fwd9b(rows, SEC):
    b = len(rows); Smax = max(R['nT'] for R in rows) * GWS; pad = torch.ones(2 * b, Smax, dtype=torch.bool, device=DEV); E = {li: [torch.zeros(2 * b, NKV, Smax, DH, dtype=torch.bfloat16, device=DEV) for _ in (0, 1)] for li in FULL}
    for r, R in enumerate(rows):
        m = R['nT'] * GWS; pad[r, :m] = False; pad[r + b, :m] = False; src = R['sj'] if R['neg'] == 'other' else R['si']
        for li in FULL:
            for w in (0, 1):
                E[li][w][r, :, :m] = SEC[R['si']][li][w][:, :m]; E[li][w][r + b, :, :m] = SEC[src][li][w][:, :m]
                if R['neg'] == 'swap':
                    for t in R['ev']: E[li][w][r + b, :, t * GWS:(t + 1) * GWS] = SEC[R['sj']][li][w][:, t * GWS:(t + 1) * GWS]
    idl = [R['ids'] for R in rows]; mps = [QMP + GWS * R['nT'] for R in rows]; R9b['last'] = torch.tensor([len(t) - 1 for t in idl + idl], device=DEV); R9b['cap'] = {}
    try: sc = readY('val', idl + idl, mps + mps, {li: tuple(E[li]) for li in FULL}, pad, True); cap = R9b['cap']
    finally: R9b['cap'] = None
    with torch.no_grad(): non = readY('val', idl, mps)
    return sc[:b], sc[b:], non, cap
def att_terms(rows, cap):
    terms = []; shares = []
    for r, R in enumerate(rows):
        if R['full']: continue
        ent = torch.tensor([t * GWS + j for t in R['ev'] for j in range(GWS)], device=DEV); uni = len(ent) / (R['nT'] * GWS); a = torch.stack([cap[li][r][:, ent].sum(-1) for li in FULL])
        terms.append((-torch.log(a + 1e-6)).mean()); shares.append(float(a.mean()) / uni)
    return (torch.stack(terms).mean() if terms else None), shares
@torch.no_grad()
def validate9b(step, OUTD, items=None):
    items = items or VALI; t0 = time.time(); c = dict(own=0, other=0, none=0); sh = []
    for it in items:
        ctx = vctx(it['video']); T = ctx['T']; mp = QMP + GWS * T; n = it['n_opt']; ev = sorted(set(int(a) for a in it['segs']))
        if it['id'] not in NONE9: NONE9[it['id']] = int(int(np.argmax(read1('val', it['x'], 0, QMP))) == it['gt'])
        c['none'] += NONE9[it['id']]; R9['probe'] = {}; so = gread('val', it['x'], 0, mp, ctx['secs']['own'], n); pr = R9['probe']; R9['probe'] = None; c['own'] += int(int(np.argmax(so)) == it['gt'])
        c['other'] += int(int(np.argmax(gread('val', it['x'], 0, mp, ctx['secs']['other'], n))) == it['gt'])
        if len(ev) < T: ent = torch.tensor([t * GWS + j for t in ev for j in range(GWS)]); sh.append(float(np.mean([float(pr[li][h, ent].sum()) for li in FULL for h in range(HQn)])) / (len(ent) / (T * GWS)))
    r = dict(step=step, n=len(items), **c, att_share=round(float(np.mean(sh)), 3), sec=round(time.time() - t0, 1), job=JOB, gate_absmean=round(float(GP.abs().mean()), 5), gate_absmax=round(float(GP.abs().max()), 5)); print('VAL', json.dumps(r), flush=True)
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
    return r
def train9b(arm, nsteps, OUTD, SEC, items, smoke=False):
    os.makedirs(OUTD, exist_ok=True); R9['qlora'] = True; GP.data.zero_(); GP.requires_grad_(True); byid = {it['id']: it for it in items}
    for li in FULL: QB[li].data.zero_()
    for p in QP: p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=[GP], lr=A9.gate_lr, weight_decay=0.0), dict(params=QP, lr=A9.lr_q, weight_decay=0.01)])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, A9.steps))))))
    order = make_order(len(items), A9.steps, A9.bs, A9.seed); SP = f'{OUTD}/state.pt'; start = 0
    if os.path.exists(SP) and not smoke:
        st = ck_load(os.path.relpath(SP, B)); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']; print('RESUMED at step', start, flush=True)
    if start == 0 and not smoke: validate9b(0, OUTD); torch.save(ck_state(arm, 0), f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); rows = rows_b(step, items, order, A9.bs, byid); own, oth, non, cap = fwd9b(rows, SEC); l, m = loss9(rows, own, oth, non); la, shares = att_terms(rows, cap)
        if AB.watt > 0 and la is not None:
            l.backward(retain_graph=True); gs = torch.autograd.grad(AB.watt * la, QP, allow_unused=True)
            for p, g_ in zip(QP, gs):
                if g_ is not None: p.grad = g_ if p.grad is None else p.grad + g_
        else: l.backward()
        g = dict(gG=gnorm([GP]), gQ=gnorm(QP)); torch.nn.utils.clip_grad_norm_([GP] + QP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, arm=arm, ce=round(m['ce'] / A9.bs, 4), kl=round(m['kl'] / A9.bs, 5), att=(round(float(la), 4) if la is not None else None), att_share=(round(float(np.mean(shares)), 3) if shares else None), n_att=len(shares), n_swap=sum(R['neg'] == 'swap' for R in rows),
                 own=m['own'], other=m['other'], none=m['none'], gG=round(g['gG'], 4), gQ=round(g['gQ'], 5), gate_absmean=round(float(GP.abs().mean()), 5), qB_absmax=round(max(float(QB[li].abs().max()) for li in FULL), 6), lr=[round(x, 7) for x in sched.get_last_lr()], sec=round(time.time() - t1, 2), job=JOB, gpu=GPU)
        acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm=arm, step=step + 1, ce=round(float(np.mean([x['ce'] for x in w])), 4), kl=round(float(np.mean([x['kl'] for x in w])), 5), att=round(float(np.mean([x['att'] for x in w if x['att'] is not None])), 4), att_share=round(float(np.mean([x['att_share'] for x in w if x['att_share'] is not None])), 3),
                  swaps=sum(x['n_swap'] for x in w), acc_own=round(sum(x['own'] for x in w) / (len(w) * A9.bs), 3), acc_neg=round(sum(x['other'] for x in w) / (len(w) * A9.bs), 3), acc_qonly=round(sum(x['none'] for x in w) / (len(w) * A9.bs), 3), gG=r['gG'], gQ=r['gQ'], gate_absmean=r['gate_absmean'], qB_absmax=r['qB_absmax'],
                  sec_step=round(float(np.mean([x['sec'] for x in w])), 2), el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % A9.val_every == 0 and not smoke:
            validate9b(step + 1, OUTD); torch.save(ck_state(arm, step + 1), f'{OUTD}/val_step{step + 1}.pt'); torch.save(dict(ck_state(arm, step + 1), opt=opt.state_dict(), sched=sched.state_dict()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    GP.requires_grad_(False)
    for p in QP: p.requires_grad_(False)
if AB.mode == 'train':
    TS, SEC, items, info = train_data(limit=40 if AB.smoke else None); info['full_evidence_questions'] = sum(int(len(it['ev']) >= it['nT']) for it in items); print('DATA', json.dumps(info), 'arm', AB.arm, 'swapneg', AB.swapneg, 'watt', AB.watt, flush=True); json.dump(info, open(f'{R19}/data_info_{AB.arm}.json', 'w'))
    if AB.smoke: train9b(AB.arm, AB.smoke, f'{R19}/smoke_{AB.arm}', SEC, items, smoke=True); R9['qlora'] = True; validate9b(AB.smoke, None, VALI[:12])
    else: gate0_check(VALI, vctx, f'train {AB.arm}'); train9b(AB.arm, A9.steps, f'{R19}/{AB.arm}', SEC, items); torch.save(ck_state(AB.arm, A9.steps), f'{R19}/{AB.arm}/final.pt'); print('TRAIN_DONE', flush=True)
elif AB.mode == 'eval':
    arm = AB.arm; R9['qlora'] = True; ck_load(AB.ckpt); S_ = AB.set; tag = arm; fo = f'{R19}/eval/{tag}_{S_}.jsonl'; items = LVBI if S_ == 'lvb' else VALI; t0 = time.time(); out = []; cur = None; ctx = None; tw = 0.0; info = []
    done = {json.loads(l)['id'] for l in open(fo + '.part')} if os.path.exists(fo + '.part') else set()
    with open(fo + '.part', 'a') as f:
        for it in items:
            if it['video'] != cur:
                del ctx; torch.cuda.empty_cache(); t1 = time.time(); cur = it['video']; ctx = lvb_ctx(cur) if S_ == 'lvb' else val_ctx(cur); tw += time.time() - t1; info.append(dict(video=cur, T=ctx['T'], groups=len(ctx['G'])))
                if len(info) == 1: cache_check(ctx, f'eval {tag} {S_}'); gate0_check([i_ for i_ in items if i_['video'] == cur], lambda v_: ctx, f'eval {tag} {S_}')
            if it['id'] in done: continue
            f.write(json.dumps(eval_one(it, ctx, arm)) + '\n'); f.flush(); out.append(it['id'])
            if len(out) % 50 == 0: print('Q', tag, S_, len(out), round(time.time() - t0, 1), flush=True)
        f.write(json.dumps(dict(kind='meta', tag=tag, arm=arm, set=S_, ckpt=AB.ckpt, n=len(items), sec=round(time.time() - t0, 1), sec_writes=round(tw, 1), gpu=GPU, job=JOB, videos=info, gate=[[round(float(v), 5) for v in row] for row in GP.detach().cpu()],
                           qB_absmax=max(float(QB[li].abs().max()) for li in FULL))) + '\n')
    os.replace(fo + '.part', fo); print('EVAL', tag, S_, len(items), round(time.time() - t0, 1), flush=True)
print('ALL_DONE9B', flush=True)
