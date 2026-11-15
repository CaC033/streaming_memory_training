"""ovo-121: retrain the single-segment K/V LoRA with random distance. Setup = ovo-118 arm L (projector frozen at results/r104/warm/final.pt, rank-16
K/V LoRA active only in the segment writes, the same 2,221 training questions, the same data order / option orders / negatives (m118.batch, seed
118), loss = CE(correct letter | own evidence) + 1.0 * KL(question-only || other video's segment), batch 16, AdamW lr 1e-4 wd 0.01, warm-up 10,
cosine to 0.1x, grad clip 1.0), with ONE change in training: the positions. Per sample (separate random stream, seed 121): gap g between the last
evidence slot and the question = 0 with probability 0.25, otherwise uniform on 1..140 (capped at 142 - number of evidence segments); start slot s
uniform on 0..142 - n - g; evidence segment j is written at slot s + j (positions QMP+1+10(s+j)..), the question at QMP + 10(s + n + g) + 1; the
slots in between are empty. The other-video negative is written at the same slots and the question-only KL target is read at the same position.
Arms: D = from LoRA B = 0 (m110lora init, as ovo-118), 1,000 updates; Dft = from results/r118/L/final.pt, 500 updates (schedule over its own 500).
Validation monitor every 100 updates (209 questions, original order, one read at a time): own evidence at gap 0 (ovo-118 read), own evidence at
slots 20.. with a gap of 100 empty slots, other video at gap 0, question only. Checkpoint results/r121/<arm>/val_step<N>.pt at every point.
Evaluation (--mode eval): weight sets L (= ovo-118 arm L, recomputed in the same job), D, Dft, one after another in the SAME job; per question:
none; a (evidence unmerged at the front, question right after); aoth (other video's evidence segments at the front); b (evidence unmerged at its
original slots, question after all T slots); d (LVBench: system-rule merged evidence groups in place); own / other / swap (all segments present:
LVBench merged to 51 groups, validation unmerged; evidence group(s) swapped for the other's). Caption check = m118.cap_eval.
Uses m119.py (snapshot results/r121/m119_snapshot.py; through it the m118 / m117 snapshots) as a library, unchanged."""
import os, sys, json, shutil, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--arm', default='D'); ap1.add_argument('--steps', type=int, default=1000); ap1.add_argument('--set', default='lvb'); ap1.add_argument('--part', type=int, default=0)
ap1.add_argument('--nparts', type=int, default=1); ap1.add_argument('--wsets', default='L,D,Dft'); ap1.add_argument('--smoke', type=int, default=0); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r121'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m119_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m119.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m119.py', '--mode', 'lib', '--out', 'results/r121']; __file__ = f'{HERE}/m119.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
WPATH = {'L': 'results/r118/L/final.pt', 'D': 'results/r121/D/final.pt', 'Dft': 'results/r121/Dft/final.pt'}; NODE = os.environ.get('SLURMD_NODENAME', '')
def set_w(name):
    lora_reinit()
    if name != 'B0': st = torch.load(f'{B}/{WPATH[name]}', map_location='cpu', weights_only=False); print('weights', name, 'step', st['step'], 'tensors', LZ.load(st['lora']), flush=True)
    for p in LZ.params(): p.requires_grad_(False)
def draw_pos(step, rows, zero=False):
    rng = random.Random(121 * 1000003 + step)
    for R in rows:
        n = len(R['Wo']); g = 0 if rng.random() < 0.25 else rng.randint(1, 140); g = min(g, 142 - n); s = rng.randint(0, 142 - n - g)
        if zero: s = 0; g = 0
        R['s'] = s; R['g'] = g; R['mp'] = QMP + GWS * (s + n + g)
def fwdD(rows, proj):
    """m118.fwd with per-row slots / question positions. Yields (row indices, own scores, other scores, question-only scores at the same position)."""
    by = {}
    for r, R in enumerate(rows): by.setdefault(len(R['Wo']), []).append(r)
    for ns, idx in sorted(by.items()):
        U = len(idx); Wc = np.concatenate([rows[r]['Wo'] for r in idx] + [rows[r]['Wx'] for r in idx]).astype(np.float32); sl = [rows[r]['s'] + j for r in idx for j in range(ns)]
        K = writeX(proj(torch.from_numpy(Wc).to(DEV)), sl + sl, True)
        sec = {li: tuple(T.view(2 * U, ns, T.shape[1], GWS, T.shape[-1]).permute(0, 2, 1, 3, 4).reshape(2 * U, T.shape[1], GWS * ns, T.shape[-1]) for T in K[li]) for li in FULL}
        idl = [rows[r]['ids'] for r in idx]; mps = [rows[r]['mp'] for r in idx]; sc = readY('val', idl + idl, mps + mps, sec)
        with torch.no_grad(): non = readY('val', idl, mps)
        yield idx, sc[:U], sc[U:], non
@torch.no_grad()
def validate121(step, OUTD, items=None):
    items = items or VALI; t1 = time.time(); c = dict(own=0, own_far=0, other=0, none=0)
    for it in items:
        lg = eval_single(it, PROJW, allk=False, none=it['id'] not in NONE0)
        if it['id'] not in NONE0: NONE0[it['id']] = int(int(np.argmax(lg['none@o0'])) == it['gt'])
        c['none'] += NONE0[it['id']]; c['own'] += int(int(np.argmax(lg['own@o0'])) == it['gt']); c['other'] += int(int(np.argmax(lg['other@o0'])) == it['gt'])
        ns = len(it['segs']); so = PROJW(torch.from_numpy(it['Wo']).to(DEV)); Ef = catw([write1(so[j], 20 + j, True) for j in range(ns)]); c['own_far'] += int(int(np.argmax(read1('val', it['x'], 0, QMP + GWS * (20 + ns + 100), Ef, {}))) == it['gt'])
    r = dict(step=step, n=len(items), **c, sec=round(time.time() - t1, 1), job=JOB, node=NODE); print('VAL', json.dumps(r), flush=True)
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
    return r
def train121(arm, nsteps, OUTD, TR, STW, smoke=False):
    os.makedirs(OUTD, exist_ok=True); set_w('B0' if arm == 'D' else 'L'); LP = LZ.params(); LA = [m.A for m in LZ.LORA['mods'].values()]; LB = [m.B for m in LZ.LORA['mods'].values()]
    for p in LP: p.requires_grad_(True)
    opt = torch.optim.AdamW([dict(params=LP, lr=A.lr_lora, weight_decay=0.01)]); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, nsteps))))))
    order = make_order(len(TR), A.steps, A.bs, A.seed); SP = f'{OUTD}/state.pt'; start = 0; ck = lambda step: dict(arm=arm, step=step, lora=LZ.state(), VIS_RMS=float(PROJW.scale))
    if os.path.exists(SP) and not smoke:
        st = torch.load(SP, map_location='cpu', weights_only=False); LZ.load(st['lora']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']; print('RESUMED at step', start, flush=True)
    if start == 0:
        CH = dict(arm=arm, job=JOB, node=NODE, gpu=GPU)
        if arm == 'D':      # check: gap 0, start 0, B = 0 -> the training forward equals ovo-118's (m118.fwd), no-grad and grad mode
            rows = batch(0, TR, STW, order, A.bs); draw_pos(0, rows, zero=True); d0 = 0.0; d1 = 0.0
            with torch.no_grad(): ra = {tuple(i): (o.clone(), x.clone(), n.clone()) for i, o, x, n in fwd('val', rows, PROJW)}; rb = {tuple(i): (o.clone(), x.clone(), n.clone()) for i, o, x, n in fwdD(rows, PROJW)}
            for k in ra: d0 = max(d0, max(float((ra[k][w] - rb[k][w]).abs().max()) for w in (0, 1, 2)))
            ga = {tuple(i): (o.detach().clone(), x.detach().clone()) for i, o, x, n in fwd('val', rows, PROJW)}; gb = {tuple(i): (o.detach().clone(), x.detach().clone()) for i, o, x, n in fwdD(rows, PROJW)}
            for k in ga: d1 = max(d1, max(float((ga[k][w] - gb[k][w]).abs().max()) for w in (0, 1)))
            CH['gap0_B0_vs_ovo118_forward_maxdiff_nograd'] = d0; CH['gap0_B0_vs_ovo118_forward_maxdiff_grad'] = d1; CH['rows'] = len(rows)
        v = validate121(0, None if smoke else OUTD, VALI[:20] if smoke else None); CH['val_step0'] = v
        if arm == 'Dft': CH['ovo118_L_monitor_step1000'] = dict(own=172, other=146, none=118)
        print('CHECK', json.dumps(CH), flush=True); json.dump(CH, open(f'{OD}/checks_{arm}{"_smoke" if smoke else ""}.json', 'w'), indent=1)
        if not smoke: torch.save(ck(0), f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); rows = batch(step, TR, STW, order, A.bs); draw_pos(step, rows); m = dict(ce=0.0, kl=0.0, own=0, other=0, none=0)
        for idx, own, oth, non in fwdD(rows, PROJW):
            l = 0.0
            for j, r in enumerate(idx):
                n, gt = rows[r]['n'], rows[r]['gt']; lo = F2.log_softmax(own[j, :n], -1); lx = F2.log_softmax(oth[j, :n], -1); ln_ = F2.log_softmax(non[j, :n], -1); ce = -lo[gt]; kl = (ln_.exp() * (ln_ - lx)).sum(); l = l + ce + A.wkl * kl
                m['ce'] += float(ce); m['kl'] += float(kl); m['own'] += int(int(lo.argmax()) == gt); m['other'] += int(int(lx.argmax()) == gt); m['none'] += int(int(ln_.argmax()) == gt)
            (l / len(rows)).backward()
        g = dict(gA=gnorm(LA), gB=gnorm(LB)); torch.nn.utils.clip_grad_norm_(LP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step(); g0 = [R for R in rows if R['g'] == 0]; gf = [R for R in rows if R['g'] > 70]
        r = dict(step=step + 1, arm=arm, ce=round(m['ce'] / A.bs, 4), kl=round(m['kl'] / A.bs, 5), own=m['own'], other=m['other'], none=m['none'], gA=round(g['gA'], 4), gB=round(g['gB'], 4), mean_gap=round(float(np.mean([R['g'] for R in rows])), 1), n_gap0=len(g0), lr=[round(x, 7) for x in sched.get_last_lr()], sec=round(time.time() - t1, 2), job=JOB, gpu=GPU)
        acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm=arm, step=step + 1, ce=round(float(np.mean([x['ce'] for x in w])), 4), kl=round(float(np.mean([x['kl'] for x in w])), 5), acc_own=round(sum(x['own'] for x in w) / (len(w) * A.bs), 3), acc_other=round(sum(x['other'] for x in w) / (len(w) * A.bs), 3),
                  acc_qonly=round(sum(x['none'] for x in w) / (len(w) * A.bs), 3), gA=r['gA'], gB=r['gB'], mean_gap=round(float(np.mean([x['mean_gap'] for x in w])), 1), sec_step=round(float(np.mean([x['sec'] for x in w])), 2), el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % A.val_every == 0 and not smoke:
            validate121(step + 1, OUTD); torch.save(ck(step + 1), f'{OUTD}/val_step{step + 1}.pt'); torch.save(dict(ck(step + 1), opt=opt.state_dict(), sched=sched.state_dict()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    for p in LP: p.requires_grad_(False)
    return ck(nsteps)
@torch.no_grad()
def ev121(it, ctx):
    S_ = it['set']; x = it['x']; n = it['n_opt']; T = ctx['T']; G = ctx['G']; mp = QMP + GWS * T; ev = ev_of(it, ctx); evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]; mem_ev = [t for g in evg for t in G[g]]; KO = ctx['KO']
    segs = sorted(int(a) for a in it['segs']); ns = len(segs); so = PROJW(torch.from_numpy(it['Wo']).to(DEV)); sx = PROJW(torch.from_numpy(it['Wx']).to(DEV)); KS = swapped(KO, ctx['KX'], mem_ev); sg = torch.tensor(segs, device=DEV)
    R_ = dict(own=(ctx['secs']['own'], mp), other=(ctx['secs']['other'], mp), swap=((merged(KS, G) if S_ == 'lvb' else flat(KS)), mp), a=(catw([write1(so[j], j, True) for j in range(ns)]), QMP + GWS * ns), aoth=(catw([write1(sx[j], j, True) for j in range(ns)]), QMP + GWS * ns),
              b=(flat({li: (KO[li][0][sg], KO[li][1][sg]) for li in FULL}), mp))
    if S_ == 'lvb': idx = torch.tensor([g * GWS + r for g in evg for r in range(GWS)], device=DEV); E = ctx['secs']['own']; R_['d'] = ({li: (E[li][0][:, :, idx], E[li][1][:, :, idx]) for li in FULL}, mp)
    LG = {}
    for k in range(n):
        LG[f'none@o{k}'] = read1(S_, x, k, QMP)
        for w, (E, mp_) in R_.items(): LG[f'{w}@o{k}'] = read1(S_, x, k, mp_, E, {})
    return dict(kind='q', set=S_, id=it['id'], video=it['video'], stem=it.get('stem', it['video']), task=it['task'], gt=int(it['gt']), n_opt=int(n), T=int(T), n_groups=len(G), n_ev_groups=len(evg), n_segs=ns, max_group=max(len(G[g]) for g in evg), last_seg=int(max(segs)), lg=LG)
if AD.mode == 'smoke':
    TR, STW, info = train_items(); print('DATA', json.dumps(info), flush=True); train121('D', 6, f'{OD}/smoke_D', TR, STW, smoke=True); t1 = time.time(); r5 = validate121(6, None, VALI[:20]); print('SMOKE val20 sec', round(time.time() - t1, 1), flush=True)
    set_w('L'); t1 = time.time(); v0 = VALL[-1]; ctx = lvb_ctx(v0); tc = time.time() - t1; its = [it for it in LVBI if it['video'] == v0][:4]; t1 = time.time(); R0 = [ev121(it, ctx) for it in its]; tq = (time.time() - t1) / len(its)
    t1 = time.time(); cv = val_ctx(VALI[0]['video']); rv = ev121(VALI[0], cv); print('SMOKE', json.dumps(dict(sec_lvb_ctx=round(tc, 1), sec_per_q_lvb=round(tq, 2), sec_val_ctx_plus_q=round(time.time() - t1, 1), keys=sorted({k.split('@')[0] for k in R0[0]['lg']}), a_o0=R0[0]['lg']['a@o0'], b_o0=R0[0]['lg']['b@o0'])), flush=True)
elif AD.mode == 'train':
    TR, STW, info = train_items(); print('DATA', json.dumps(info), 'arm', AD.arm, 'steps', AD.steps, flush=True); json.dump(info, open(f'{OD}/data_info_{AD.arm}.json', 'w')); st = train121(AD.arm, AD.steps, f'{OD}/{AD.arm}', TR, STW); torch.save(st, f'{OD}/{AD.arm}/final.pt'); print('TRAIN_DONE', AD.arm, flush=True)
elif AD.mode == 'eval':
    S_ = AD.set; items = LVBI if S_ == 'lvb' else VALI; vids = []
    for it in items:
        if it['video'] not in vids: vids.append(it['video'])
    mine = set(vids[AD.part::AD.nparts]); items = [it for it in items if it['video'] in mine]
    for W_ in AD.wsets.split(','):
        fo = f'{OD}/eval/{W_}_{S_}_part{AD.part}.jsonl'
        if os.path.exists(fo): continue
        set_w(W_); t0 = time.time(); cur = None; ctx = None; n = 0; done = {json.loads(l)['id'] for l in open(fo + '.tmp')} if os.path.exists(fo + '.tmp') else set()
        with open(fo + '.tmp', 'a') as f:
            for it in items:
                if it['video'] != cur: del ctx; torch.cuda.empty_cache(); cur = it['video']; ctx = lvb_ctx(cur) if S_ == 'lvb' else val_ctx(cur)
                if it['id'] in done: continue
                f.write(json.dumps(ev121(it, ctx)) + '\n'); f.flush(); n += 1
                if n % 50 == 0: print('Q', W_, S_, AD.part, n, round(time.time() - t0, 1), flush=True)
            f.write(json.dumps(dict(kind='meta', wset=W_, set=S_, part=AD.part, n=len(items), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE)) + '\n')
        os.replace(fo + '.tmp', fo); print('EVAL', W_, S_, AD.part, len(items), round(time.time() - t0, 1), flush=True)
        if S_ == 'val' and AD.part == 0: cap_eval(W_, PROJW)
print('ALL_DONE121', flush=True)
