"""ovo-125: stage-1 alignment retrained from scratch on the existing data, projector only (Qwen frozen, no LoRA; every write with the LoRA off).
Data = results/r125/segs.json (m125prep.py: ovo-104's 11,647 Vript training segments; 10,900 trained on, 747 of 23 held-out source videos used
only to pick the checkpoint), cands.npz / cands.json (m125c.py: 16 candidate sentences per segment and the WeMM teacher), none_ll.npy (m125n.py).
Arm A: description loss only = m104h.py's objective (the segment's WeMM vector -> Proj100 -> 8 soft tokens, written as <|vision_start|> + 8 soft +
 <|vision_end|> at slot 0 from the prefix state; description prompt DP read from QMP + GWS + 1 with only those 10 K/V entries; mean token
 cross-entropy of the stage-1 target m104lib.target_ids), batch 16 in one forward (m125lib.ceB, as ovo-122).
Arm B: the same + lam * KL(teacher || student) on the same 16 segments. Student: for each of the segment's 16 candidate sentences, delta = mean
 per-token log-likelihood of the sentence teacher-forced after DP with the segment's entries (written once per segment, the 16 sentences read in
 one batch; --chunk segments per forward) minus the precomputed value with no entries; q = softmax(delta / tau_s), tau_s one learnable scalar
 (log-parametrised, start --tau_s0, its own AdamW group lr 3e-3, no weight decay). Teacher p = softmax(WeMM cosine / tau_t), fixed.
Both: Proj100 from scratch (torch seed 125, the same initial weights), AdamW lr 3e-4 wd 0.01, warm-up 20, cosine to 0.1x over --steps (2,000),
 projector grad clip 1.0, dropout 0.1 in training (all as m104h.py), segment order = per-epoch shuffles (seed 125), identical in both arms.
Every --val_every (250) updates: monitor on 200 fixed held-out segments (projector in eval mode) and a checkpoint results/r125/<arm>/val_step<N>.pt
 (m104h flat format). Monitor: own-description CE and the CE with another held-out video's segment (ONE segment at a time, m104lib.desc_ce + m117
 write1, as m118.cap_eval), ranking KL to the teacher and top-1 agreement (batched). Selection rule (pre-stated): A = the checkpoint (250..2,000)
 with the lowest held-out own-description CE; B = the lowest held-out (own-description CE + lam * ranking KL). -> best.pt; final.pt also kept.
Rerun 'B2' (user decision 2026-11-16, 'identical data to ovo-104'): --data ovo104 --seed 104 --steps 2892 --name B2 = arm B on exactly ovo-104's 11,568
 segments (its 150 streams; v0150 left out), m104h.py's segment order (one seed-104 shuffle repeated), no held-out split, final weights; the same
 candidate sets, teacher, lambda and tau_s as B; every 500 updates ovo-104's own 400-group validation check is logged (m118.cap_eval), not used.
--mode eval (one job, every projector in turn, no LoRA): (1) ovo-124's near-miss scoring on results/r124/items.json (identical code path to m124.py
 with the LoRA off); (2) LVBench 314 evidence-only, projector only (ovo-117 read: evidence segment(s) at the front, question right after; own /
 other video / question only; 4 option orders; one read at a time with m117 write1 / read1); (3) m118.cap_eval (ovo-104 validation, 400 groups)."""
import os, sys, json, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--arm', default='A'); ap1.add_argument('--steps', type=int, default=2000); ap1.add_argument('--lam', type=float, default=1.0)
ap1.add_argument('--tau_s0', type=float, default=0.25); ap1.add_argument('--bs', type=int, default=16); ap1.add_argument('--val_every', type=int, default=250); ap1.add_argument('--chunk', type=int, default=4); ap1.add_argument('--nval', type=int, default=200)
ap1.add_argument('--wsets', default=''); ap1.add_argument('--n', type=int, default=0); ap1.add_argument('--data', default='r125'); ap1.add_argument('--seed', type=int, default=125); ap1.add_argument('--name', default=''); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); exec(compile(open(f'{HERE}/m125lib.py').read(), f'{HERE}/m125lib.py', 'exec'), globals())
SEG = json.load(open(f'{OD}/segs.json'))['segs']; SE = json.load(open(f'{OD}/sents.json')); CZ = dict(np.load(f'{OD}/cands.npz')); CJ = json.load(open(f'{OD}/cands.json')); NONE = np.load(f'{OD}/none_ll.npy'); TAU_T = CJ['tau_t']
STREAMS = {o['stream']: o for o in load_streams()}; TWc = {}; _DT = {}
def vec(i):
    x = SEG[i]
    if x['stream'] not in TWc: TWc[x['stream']] = np.load(f"{TD4}/{x['stream']}.npz")['tile'].astype(np.float32)
    return TWc[x['stream']][x['t']]
def dtg(i):
    if i not in _DT: _DT[i] = target_ids(STREAMS[SEG[i]['stream']], [SEG[i]['t']])
    return _DT[i]
def teacher(idx):
    z = CZ['cos'][idx] / TAU_T; z = z - z.max(1, keepdims=True); p = np.exp(z); return torch.from_numpy(p / p.sum(1, keepdims=True)).to(DEV).float()
TRI = [i for i, x in enumerate(SEG) if x['split'] == 'train']; HEL = [i for i, x in enumerate(SEG) if x['split'] == 'held' and CZ['rank'][i]]; HV = sorted(random.Random(125).sample(HEL, min(AD.nval, len(HEL))))
def wr(idx, proj): return writeX(proj(torch.from_numpy(np.stack([vec(i) for i in idx])).to(DEV)), [0] * len(idx), False)
def desc_loss(idx, proj): return ceB([dtg(i) for i in idx], QMP + GWS, wr(idx, proj))
def rank_delta(idx, proj):
    Kv = wr(idx, proj); ii = torch.arange(len(idx), device=DEV).repeat_interleave(16); ce = ceB([tid(SE[int(s)]['s']) for i in idx for s in CZ['C'][i]], QMP + GWS, {li: (Kv[li][0][ii], Kv[li][1][ii]) for li in FULL})
    return (-ce).view(len(idx), 16).float() - torch.from_numpy(np.stack([NONE[CZ['C'][i]] for i in idx])).to(DEV).float()
def kl_of(delta, idx, log_tau):
    pt = teacher(idx); lq = F2.log_softmax(delta / log_tau.exp(), -1); return (pt * (torch.log(pt.clamp_min(1e-12)) - lq)).sum(-1), pt
@torch.no_grad()
def monitor(step, proj, log_tau, arm, OUTD, items=None):
    was = proj.training; proj.eval(); items = items or HV; t1 = time.time(); own, oth = [], []; kl = 0.0; agree = 0; owntop = 0; nr = 0
    for j, i in enumerate(items):
        k = (j + 1) % len(items)
        while SEG[items[k]]['video'] == SEG[i]['video']: k = (k + 1) % len(items)
        so = proj(torch.from_numpy(vec(i))[None].to(DEV))[0]; sx = proj(torch.from_numpy(vec(items[k]))[None].to(DEV))[0]
        reset(c0); own.append(float(desc_ce(c0, QMP + GWS, dtg(i), write1(so, 0, False), {}))); reset(c0); oth.append(float(desc_ce(c0, QMP + GWS, dtg(i), write1(sx, 0, False), {})))
    reset(c0)
    for b in range(0, len(items), AD.chunk):
        ch = items[b:b + AD.chunk]; d = rank_delta(ch, proj); k_, pt = kl_of(d, ch, log_tau); kl += float(k_.sum()); agree += int((d.argmax(1) == pt.argmax(1)).sum()); owntop += int(sum(int(CZ['T'][i][int(a)] == 0) for i, a in zip(ch, d.argmax(1).tolist()))); nr += len(ch)
    own, oth = np.array(own), np.array(oth); proj.train(was); tau = float(log_tau.exp())
    r = dict(step=step, arm=arm, n=len(items), ce_own=float(own.mean()), ce_other=float(oth.mean()), own_lt_other=int((own < oth).sum()), kl=kl / nr, tau_s=tau, top1_agrees_with_teacher=agree / nr, own_sentence_on_top=owntop / nr, sec=round(time.time() - t1, 1), job=JOB, node=NODE)
    r['sel'] = r['ce_own'] + (AD.lam * r['kl'] if arm == 'B' else 0.0); print('VAL', json.dumps(r), flush=True)
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
    return r
def mon104(step, proj, OUTD, log_tau):      # ovo-104's own check (m104h.validate / m118.cap_eval: its 400 validation groups, one read at a time); for the record only, nothing is selected on it
    was = proj.training; proj.eval(); tag = f'{os.path.basename(OUTD)}_step{step}'; cap_eval(tag, proj); proj.train(was); c_ = json.load(open(f'{R18}/eval/{tag}_cap.json'))
    r = dict(step=step, kind='val400', ce_own=c_['ce_own'], ce_other=c_['ce_other'], own_lt_other=c_['own_lt_other'], tau_s=float(log_tau.exp()), sec=c_['sec'], job=JOB, node=NODE); print('VAL', json.dumps(r), flush=True); open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
def train(arm, nsteps, OUTD, smoke=False):
    os.makedirs(OUTD, exist_ok=True); proj = fresh_proj(AD.seed); proj.train(); log_tau = torch.nn.Parameter(torch.tensor(math.log(AD.tau_s0), device=DEV)); PP = list(proj.parameters())
    opt = torch.optim.AdamW([dict(params=PP, lr=3e-4, weight_decay=0.01)] + ([dict(params=[log_tau], lr=3e-3, weight_decay=0.0)] if arm == 'B' else []))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, nsteps))))))
    order = []
    if AD.data == 'ovo104':     # exactly ovo-104's list and order (m104h.py): its 150 streams / 11,568 segments in m104h.items('train') order, ONE shuffle with seed 104 repeated every pass
        TRL = [i for i, x in enumerate(SEG) if x['stream'] != 'v0150']; assert len(TRL) == 11568 and len({SEG[i]['stream'] for i in TRL}) == 150 and (smoke or nsteps == int(math.ceil(len(TRL) * 4.0 / AD.bs))), (len(TRL), nsteps)
        o_ = list(range(len(TRL))); random.Random(104).shuffle(o_); order = [TRL[j] for j in o_ * 5]
    else:
        for ep in range(int(math.ceil(nsteps * AD.bs / len(TRI))) + 1): a = list(TRI); random.Random(125 * 1000 + ep).shuffle(a); order += a
    SP = f'{OUTD}/state.pt'; start = 0
    if os.path.exists(SP) and not smoke:
        st = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(st['proj']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); log_tau.data.fill_(st['log_tau']); start = st['step']; print('RESUMED at step', start, flush=True)
    if start == 0 and not smoke:
        if AD.data != 'ovo104': monitor(0, proj, log_tau, arm, OUTD)
        save_proj(proj, f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); idx = order[step * AD.bs:(step + 1) * AD.bs]; ce = desc_loss(idx, proj).mean(); ce.backward(); gd = gnorm(PP); t2 = time.time(); kls = 0.0; ag = 0; nr = 0
        if arm == 'B':
            ridx = [i for i in idx if CZ['rank'][i]]
            for b in range(0, len(ridx), AD.chunk):
                ch = ridx[b:b + AD.chunk]; d = rank_delta(ch, proj); k_, pt = kl_of(d, ch, log_tau); (AD.lam * k_.sum() / len(idx)).backward(); kls += float(k_.sum()); ag += int((d.argmax(1) == pt.argmax(1)).sum()); nr += len(ch)
        g = gnorm(PP); torch.nn.utils.clip_grad_norm_(PP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, arm=arm, ce=round(float(ce), 4), kl=round(kls / max(nr, 1), 4), top1=round(ag / max(nr, 1), 3), tau_s=round(float(log_tau.exp()), 4), g_desc=round(gd, 3), g_all=round(g, 3), lr=round(sched.get_last_lr()[0], 7), sec=round(time.time() - t1, 2), sec_rank=round(time.time() - t2, 2), job=JOB, gpu=GPU)
        acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm=arm, step=step + 1, ce=round(float(np.mean([x['ce'] for x in w])), 4), kl=round(float(np.mean([x['kl'] for x in w])), 4), top1=round(float(np.mean([x['top1'] for x in w])), 3), tau_s=r['tau_s'], g_desc=r['g_desc'], g_all=r['g_all'],
                  sec_step=round(float(np.mean([x['sec'] for x in w])), 2), sec_rank=round(float(np.mean([x['sec_rank'] for x in w])), 2), el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % AD.val_every == 0 and not smoke:
            if AD.data != 'ovo104': monitor(step + 1, proj, log_tau, arm, OUTD)
            elif (step + 1) % 500 == 0: mon104(step + 1, proj, OUTD, log_tau)
            save_proj(proj, f'{OUTD}/val_step{step + 1}.pt')
            torch.save(dict(step=step + 1, proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log_tau=float(log_tau)), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    return proj, log_tau, acc
if AD.mode == 'smoke':
    CH = dict(gpu=GPU, job=JOB, node=NODE, train_segments=len(TRI), held_for_monitor=len(HV), tau_t=TAU_T); P4 = load_proj100(f'{B}/results/r104/warm/final.pt').eval(); idx = TRI[:8]; lt0 = torch.tensor(math.log(AD.tau_s0), device=DEV)
    with torch.no_grad():       # (1) batched reads vs the one-by-one reference, with the ovo-104 projector
        a = desc_loss(idx, P4).float().cpu().numpy(); ref = []
        for i in idx: so = P4(torch.from_numpy(vec(i))[None].to(DEV))[0]; reset(c0); ref.append(float(desc_ce(c0, QMP + GWS, dtg(i), write1(so, 0, False), {})))
        ri = [i for i in idx if CZ['rank'][i]][:2]; d = rank_delta(ri, P4).cpu().numpy(); dr = []
        for i in ri:
            so = P4(torch.from_numpy(vec(i))[None].to(DEV))[0]; Ei = write1(so, 0, False); row = []
            for s in CZ['C'][i]: tg = tid(SE[int(s)]['s']); reset(c0); w_ = -float(desc_ce(c0, QMP + GWS, tg, Ei, {})); reset(c0); row.append(w_ + float(desc_ce(c0, QMP, tg)))
            dr.append(row)
        reset(c0); dr = np.array(dr); CH['desc_ce_batched_vs_one_by_one'] = dict(batched_mean=float(a.mean()), one_by_one_mean=float(np.mean(ref)), maxdiff=float(np.abs(a - np.array(ref)).max()))
        CH['rank_delta_batched_vs_one_by_one'] = dict(rows=int(d.size), maxdiff=float(np.abs(d - dr).max()), meandiff=float(np.abs(d - dr).mean()), same_top1=int((d.argmax(1) == dr.argmax(1)).sum()), of=len(ri))
        kk, ag, n_ = 0.0, 0, 0      # the ovo-104 projector against the teacher on 64 training segments
        for b in range(0, 64, AD.chunk):
            ch = [i for i in TRI[1000:1064] if CZ['rank'][i]][b:b + AD.chunk]
            if ch: dd = rank_delta(ch, P4); k_, pt = kl_of(dd, ch, lt0); kk += float(k_.sum()); ag += int((dd.argmax(1) == pt.argmax(1)).sum()); n_ += len(ch)
        CH['ovo104_projector_vs_teacher'] = dict(n=n_, kl_at_tau_s0=kk / n_, top1_agrees=ag / n_)
        pj = fresh_proj(125); pj.train(); c_, k_, n_ = [], 0.0, 0      # (2) sizes of the two loss terms at step 0 (fresh projector, training mode) -> lambda
        for b in range(4):
            ib = TRI[2000 + 16 * b:2016 + 16 * b]; c_.append(float(desc_loss(ib, pj).mean()))
            for q in range(0, 16, AD.chunk):
                ch = [i for i in ib[q:q + AD.chunk] if CZ['rank'][i]]
                if ch: kq, _ = kl_of(rank_delta(ch, pj), ch, lt0); k_ += float(kq.sum()); n_ += len(ch)
        CH['step0'] = dict(desc_ce=float(np.mean(c_)), kl=k_ / n_, lambda_equal_size=float(np.mean(c_)) / (k_ / n_), tau_s0=AD.tau_s0, teacher_kl_to_uniform=CJ['kl_teacher_vs_uniform_mean'])
    print('CHECK', json.dumps(CH), flush=True); lam0 = AD.lam; AD.lam = round(CH['step0']['lambda_equal_size'], 1)
    for arm in ('A', 'B'):      # (3) timing
        torch.cuda.reset_peak_memory_stats(); pj, lt, acc = train(arm, 10, f'{OD}/smoke_{arm}', smoke=True); CH[f'sec_per_update_{arm}'] = round(float(np.mean([x['sec'] for x in acc[3:]])), 3); CH[f'sec_rank_{arm}'] = round(float(np.mean([x['sec_rank'] for x in acc[3:]])), 3); CH[f'gb_{arm}'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        CH[f'grad_desc_vs_all_{arm}'] = [acc[-1]['g_desc'], acc[-1]['g_all']]
    t1 = time.time(); r = monitor(10, pj, lt, 'B', None, HV[:40]); CH['sec_monitor_40'] = round(time.time() - t1, 1); CH['lambda_used_in_smoke'] = AD.lam
    json.dump(CH, open(f'{OD}/smoke_checks.json', 'w'), indent=1); print('SMOKE', json.dumps(CH), flush=True)
elif AD.mode == 'train':
    OUTD = f'{OD}/{AD.name or AD.arm}'; proj, log_tau, acc = train(AD.arm, AD.steps, OUTD); save_proj(proj, f'{OUTD}/final.pt'); V = {}
    if AD.data == 'ovo104':
        shutil.copyfile(f'{OUTD}/final.pt', f'{OUTD}/best.pt'); json.dump(dict(arm=AD.arm, name=AD.name, rule='final weights, as ovo-104 (no held-out selection)', lam=AD.lam, best_step=AD.steps, steps=AD.steps, last_step=AD.steps, tau_s_final=float(log_tau.exp()), data='ovo104: 11,568 segments, 150 streams, m104h order (seed 104)', seed=AD.seed), open(f'{OUTD}/selected.json', 'w'), indent=1)
        print('TRAIN_DONE', AD.name, 'final', flush=True); print('ALL_DONE125', flush=True); sys.exit(0)
    for r in map(json.loads, open(f'{OUTD}/val.jsonl')): V[r['step']] = r
    best = min((s for s in V if s > 0), key=lambda s: (V[s]['sel'], -s)); shutil.copyfile(f'{OUTD}/val_step{best}.pt', f'{OUTD}/best.pt')
    json.dump(dict(arm=AD.arm, rule='lowest held-out own-description CE' if AD.arm == 'A' else 'lowest held-out (own-description CE + lam * ranking KL)', lam=AD.lam, best_step=best, best=V[best], final=V[AD.steps], tau_s_final=float(log_tau.exp()), steps=AD.steps), open(f'{OUTD}/selected.json', 'w'), indent=1)
    print('TRAIN_DONE', AD.arm, 'best', best, json.dumps(V[best]), flush=True)
elif AD.mode == 'eval':
    WP = dict(P104=f'{B}/results/r104/warm/final.pt')
    for arm in ('A', 'B', 'B2'):
        if not os.path.exists(f'{OD}/{arm}/selected.json'): continue
        sj = json.load(open(f'{OD}/{arm}/selected.json')); WP[arm] = f'{OD}/{arm}/best.pt'
        if sj['best_step'] != sj.get('last_step', sj['steps']): WP[f'{arm}final'] = sj.get('last_path') or f'{OD}/{arm}/final.pt'      # last available checkpoint (arm A was cancelled after update 1,750)
    IT = json.load(open(f'{B}/results/r124/items.json'))['items']; IT = IT[:AD.n] if AD.n else IT; KS = ('own', 'n1', 'n2', 'n3'); TW4 = {}; NN = {}; LN = {}; items = LVBI[:AD.n] if AD.n else LVBI
    def v4(stream, t):
        if stream not in TW4: TW4[stream] = np.load(f'{TD4}/{stream}.npz')['tile'].astype(np.float32)
        return TW4[stream][t]
    def ll(tg, mp, E=None):
        reset(c0); return -float(desc_ce(c0, mp, tg, E, {}) if E is not None else desc_ce(c0, mp, tg))
    with torch.no_grad():
        for W_ in (AD.wsets.split(',') if AD.wsets else list(WP)):
            proj = load_proj100(WP[W_]).eval(); lora_reinit(); fo = f'{OD}/eval/nm_{W_}.jsonl'; t0 = time.time()
            if not os.path.exists(fo):
                with open(fo + '.tmp', 'w') as f:
                    for it in IT:
                        sg = dict(own=(it['stream'], it['t']), **{k: (it[k]['stream'], it[k]['t']) for k in KS[1:]}); soft = proj(torch.from_numpy(np.stack([v4(*sg[k]) for k in KS])).to(DEV)); Ek = {k: write1(soft[j], 0, False) for j, k in enumerate(KS)}; T = {k: tid(it[k]['sent']) for k in KS}; r = dict(kind='q', id=it['id'], w=W_)
                        for k in KS: r[f'own_seg:{k}'] = ll(T[k], QMP + GWS, Ek['own'])
                        for k in KS[1:]: r[f'{k}_seg:own'] = ll(T['own'], QMP + GWS, Ek[k])
                        for k in KS:
                            if it[k]['sent'] not in NN: NN[it[k]['sent']] = ll(T[k], QMP)
                            r[f'none:{k}'] = NN[it[k]['sent']]
                        r['none_again:own'] = ll(T['own'], QMP); f.write(json.dumps(r) + '\n')
                    f.write(json.dumps(dict(kind='meta', w=W_, n=len(IT), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, ckpt=WP[W_])) + '\n')
                os.replace(fo + '.tmp', fo); print('NM', W_, len(IT), round(time.time() - t0, 1), flush=True)
            fo = f'{OD}/eval/{W_}_lvb.jsonl'; t0 = time.time()
            if not os.path.exists(fo):
                out = []
                for it in items:
                    x = it['x']; n = it['n_opt']; ns = len(it['segs']); mpS = QMP + GWS * ns; so, sx = proj(torch.from_numpy(it['Wo']).to(DEV)), proj(torch.from_numpy(it['Wx']).to(DEV)); LG = {}
                    Eo = catw([write1(so[j], j, False) for j in range(ns)]); Ex = catw([write1(sx[j], j, False) for j in range(ns)])
                    for k in range(n):
                        if (it['id'], k) not in LN: LN[(it['id'], k)] = read1('lvb', x, k, QMP)
                        LG[f'none@o{k}'] = LN[(it['id'], k)]; LG[f'own@o{k}'] = read1('lvb', x, k, mpS, Eo, {}); LG[f'other@o{k}'] = read1('lvb', x, k, mpS, Ex, {})
                    out.append(qrow(it, LG))
                with open(fo + '.tmp', 'w') as f:
                    for r in out: f.write(json.dumps(r) + '\n')
                    f.write(json.dumps(dict(kind='meta', w=W_, n=len(out), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, ckpt=WP[W_])) + '\n')
                os.replace(fo + '.tmp', fo); print('LVB', W_, len(out), round(time.time() - t0, 1), flush=True)
            if not AD.n: cap_eval(W_, proj)
print('ALL_DONE125', flush=True)
