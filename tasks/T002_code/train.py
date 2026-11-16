"""t002 step 5 (GPU): stage-1 projector training = m125.py --mode train, arm B objective (ovo-125 'B2' recipe), with paths from arguments /
environment. Qwen3.5-2B frozen, projector only, no LoRA.
Per update (batch --bs 16 segments, in one forward):
  description loss = mean over the 16 segments of the mean token cross-entropy of the segment's description target (target_ids) read after the
    description prompt DP with only the segment's 10 written entries (8 soft tokens from Proj100 between <|vision_start|> / <|vision_end|>,
    written at slot 0 from the prompt-prefix state), t002lib.ceB;
  ranking loss = lam * sum over the batch's segments that have candidates (cands.npz 'rank') of KL(teacher || student) / 16. Student: for each of
    the segment's 16 candidate sentences, delta = mean per-token log-likelihood of the sentence teacher-forced after DP with the segment's entries
    (written once per segment; the 16 sentences read in one batch; --chunk segments per forward) minus the precomputed value without entries
    (none_ll.npy); q = softmax(delta / tau_s), tau_s one learnable scalar (log-parametrised, start --tau_s0 0.25, its own AdamW group lr 3e-3,
    no weight decay). Teacher p = softmax(WeMM cosine / tau_t) (cands.npz 'cos', cands.json 'tau_t'), fixed.
  --lam default 1.0 (both loss weights 1); ovo-125 B2 used 1.8.
Proj100 from scratch (torch seed --seed 104), AdamW lr 3e-4 wd 0.01, warm-up 20, cosine to 0.1x over all updates, projector grad clip 1.0, dropout 0.1.
Order: the training list (every segment of segs.json in file order, any 'split' value, minus --exclude_streams) shuffled ONCE with random.Random(--order_seed 104) and
the same order repeated every pass; updates = ceil(N * --epochs / bs) (B2: 11,568 segments x 4 / 16 = 2,892).
Every --val_every (250) updates a separate checkpoint <out>/val_step<N>.pt (never overwritten; m104h flat format, loadable with
t002lib.load_proj100 / m100lib.load_proj100) and the resumable <out>/state.pt (projector, optimiser, schedule, tau_s, RNG states); a rerun with
the same --out resumes from state.pt. Every --val400_every (500) updates: ovo-104's 400-group validation check (t002lib.cap_eval: own-description
CE, CE with another validation stream's segment, count own < other) logged to <out>/val.jsonl (for the record only). Final weights <out>/final.pt.
Per-update log <out>/log.jsonl (same fields as m125.py).
Environment: QWEN_PATH, T002_DATA, T002_OUT (prep dir = $T002_OUT/prep, run dir = $T002_OUT/<--name>, unless --prep / --out)."""
import os, sys, json, math, random, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--lam', type=float, default=1.0); ap1.add_argument('--tau_s0', type=float, default=0.25)
ap1.add_argument('--bs', type=int, default=16); ap1.add_argument('--chunk', type=int, default=4); ap1.add_argument('--epochs', type=float, default=4.0); ap1.add_argument('--steps', type=int, default=0)
ap1.add_argument('--val_every', type=int, default=250); ap1.add_argument('--val400_every', type=int, default=500); ap1.add_argument('--seed', type=int, default=104); ap1.add_argument('--order_seed', type=int, default=104)
ap1.add_argument('--exclude_streams', default=''); ap1.add_argument('--prep', default=''); ap1.add_argument('--out', default=''); ap1.add_argument('--name', default='stage1')
ap1.add_argument('--stop_after', type=int, default=0, help='stop after this many updates of this run (timing / checks); no final.pt')
AD = ap1.parse_args()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from t002lib import *
OD = AD.prep or f"{os.environ['T002_OUT']}/prep"; OUTD = AD.out or f"{os.environ['T002_OUT']}/{AD.name}"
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
def wr(idx, proj): return writeX(proj(torch.from_numpy(np.stack([vec(i) for i in idx])).to(DEV)), [0] * len(idx), False)
def desc_loss(idx, proj): return ceB([dtg(i) for i in idx], QMP + GWS, wr(idx, proj))
def rank_delta(idx, proj):
    Kv = wr(idx, proj); ii = torch.arange(len(idx), device=DEV).repeat_interleave(16); ce = ceB([tid(SE[int(s)]['s']) for i in idx for s in CZ['C'][i]], QMP + GWS, {li: (Kv[li][0][ii], Kv[li][1][ii]) for li in FULL})
    return (-ce).view(len(idx), 16).float() - torch.from_numpy(np.stack([NONE[CZ['C'][i]] for i in idx])).to(DEV).float()
def kl_of(delta, idx, log_tau):
    pt = teacher(idx); lq = F2.log_softmax(delta / log_tau.exp(), -1); return (pt * (torch.log(pt.clamp_min(1e-12)) - lq)).sum(-1), pt
EXC = set(s for s in AD.exclude_streams.split(',') if s)
TRL = [i for i, x in enumerate(SEG) if x['stream'] not in EXC]      # every segment of segs.json (as B2: no held-out split), file order
NSTEPS = AD.steps or int(math.ceil(len(TRL) * AD.epochs / AD.bs))
def mon104(step, proj, OUTD, log_tau):      # ovo-104's own check (m118.cap_eval: its 400 validation groups, one read at a time); for the record only
    was = proj.training; proj.eval(); tag = f'{os.path.basename(OUTD.rstrip("/"))}_step{step}'; c_ = cap_eval(tag, proj, f'{OUTD}/eval'); proj.train(was)
    r = dict(step=step, kind='val400', ce_own=c_['ce_own'], ce_other=c_['ce_other'], own_lt_other=c_['own_lt_other'], tau_s=float(log_tau.exp()), sec=c_['sec'], job=JOB, node=NODE); print('VAL', json.dumps(r), flush=True); open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
def train(nsteps, OUTD):
    arm = 'B'; os.makedirs(OUTD, exist_ok=True); proj = fresh_proj(AD.seed); proj.train(); log_tau = torch.nn.Parameter(torch.tensor(math.log(AD.tau_s0), device=DEV)); PP = list(proj.parameters())
    opt = torch.optim.AdamW([dict(params=PP, lr=3e-4, weight_decay=0.01)] + [dict(params=[log_tau], lr=3e-3, weight_decay=0.0)])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, nsteps))))))
    o_ = list(range(len(TRL))); random.Random(AD.order_seed).shuffle(o_); order = [TRL[j] for j in o_ * (int(math.ceil(nsteps * AD.bs / len(TRL))) + 1)]
    SP = f'{OUTD}/state.pt'; start = 0
    if os.path.exists(SP):
        st = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(st['proj']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); log_tau.data.fill_(st['log_tau']); start = st['step']
        if 'rng_cuda' in st: torch.cuda.set_rng_state(st['rng_cuda']); torch.set_rng_state(st['rng_cpu'])
        print('RESUMED at step', start, flush=True)
    if start == 0: save_proj(proj, f'{OUTD}/val_step0.pt')
    json.dump(dict(vars(AD), nsteps=nsteps, train_segments=len(TRL), streams=len({SEG[i]['stream'] for i in TRL}), tau_t=TAU_T, gpu=GPU, job=JOB), open(f'{OUTD}/args_{start}.json', 'w'), indent=1)
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats(); end = min(nsteps, start + AD.stop_after) if AD.stop_after else nsteps
    for step in range(start, end):
        t1 = time.time(); idx = order[step * AD.bs:(step + 1) * AD.bs]; ce = desc_loss(idx, proj).mean(); ce.backward(); gd = gnorm(PP); t2 = time.time(); kls = 0.0; ag = 0; nr = 0
        ridx = [i for i in idx if CZ['rank'][i]]
        for b in range(0, len(ridx), AD.chunk):
            ch = ridx[b:b + AD.chunk]; d = rank_delta(ch, proj); k_, pt = kl_of(d, ch, log_tau); (AD.lam * k_.sum() / len(idx)).backward(); kls += float(k_.sum()); ag += int((d.argmax(1) == pt.argmax(1)).sum()); nr += len(ch)
        g = gnorm(PP); torch.nn.utils.clip_grad_norm_(PP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, arm=arm, ce=round(float(ce), 4), kl=round(kls / max(nr, 1), 4), top1=round(ag / max(nr, 1), 3), tau_s=round(float(log_tau.exp()), 4), g_desc=round(gd, 3), g_all=round(g, 3), lr=round(sched.get_last_lr()[0], 7), sec=round(time.time() - t1, 2), sec_rank=round(time.time() - t2, 2), job=JOB, gpu=GPU)
        acc.append(r); open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if (step + 1) % 50 == 0 or AD.stop_after:
            w = acc[-50:]; print('STEP', json.dumps(dict(arm=arm, step=step + 1, ce=round(float(np.mean([x['ce'] for x in w])), 4), kl=round(float(np.mean([x['kl'] for x in w])), 4), top1=round(float(np.mean([x['top1'] for x in w])), 3), tau_s=r['tau_s'], g_desc=r['g_desc'], g_all=r['g_all'],
                  sec_step=round(float(np.mean([x['sec'] for x in w])), 2), sec_rank=round(float(np.mean([x['sec_rank'] for x in w])), 2), el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % AD.val_every == 0:
            if (step + 1) % AD.val400_every == 0: mon104(step + 1, proj, OUTD, log_tau)
            save_proj(proj, f'{OUTD}/val_step{step + 1}.pt')
            torch.save(dict(step=step + 1, proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), log_tau=float(log_tau), rng_cuda=torch.cuda.get_rng_state(), rng_cpu=torch.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    return proj, log_tau, acc, end
if AD.mode == 'train':
    print('DATA', json.dumps(dict(train_segments=len(TRL), streams=len({SEG[i]['stream'] for i in TRL}), with_ranking=int(sum(int(CZ['rank'][i]) for i in TRL)), steps=NSTEPS, lam=AD.lam, tau_t=TAU_T, gpu=GPU)), flush=True)
    proj, log_tau, acc, end = train(NSTEPS, OUTD)
    if end == NSTEPS:
        save_proj(proj, f'{OUTD}/final.pt')
        json.dump(dict(rule='final weights (no held-out selection)', lam=AD.lam, steps=NSTEPS, tau_s_final=float(log_tau.exp()), train_segments=len(TRL), seed=AD.seed, order_seed=AD.order_seed), open(f'{OUTD}/selected.json', 'w'), indent=1)
        print('TRAIN_DONE final', flush=True)
    elif acc: print('STOPPED', end, 'sec_per_update_mean_after_2', round(float(np.mean([x['sec'] for x in acc[2:]] or [0])), 3), flush=True)
print('ALL_DONE', flush=True)
