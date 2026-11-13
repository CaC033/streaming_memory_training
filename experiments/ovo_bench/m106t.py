"""ovo-106: projector trained with VideoMarathon QA on whole Vript videos (Qwen3.5-2B, WeMM-2B frozen; start = ovo-104 warm-up final weights).
Per training video: one B1 stream (segment budget carved; full snapshots at every segment end, m106lib.stream_full); its questions in chunks of
--qper; per chunk (= one update): all segments rewritten from the snapshots with the current projector -> groups merged (existing rule) ->
every question read at the stream end on the full cache (prefix + detail store + recent window + all groups) -> loss = mean over questions of
the per-question mean answer-token cross-entropy -> backward -> writes recomputed with grad from the snapshots -> AdamW step.
Validation (10 validation videos, multiple choice accuracy; streams/snapshots cached on disk once by --mode valcache): own segments / other
video's segments (next validation video's vectors cycled, written into the own slots from the own snapshots) / carved stream without segments /
detail store masked + own segments / question only (prompt prefix, question at the stream end position); open questions: answer cross-entropy
own / other / none. Multiple choice is reported three ways: full-vocabulary cross-entropy of the correct letter token, cross-entropy
after normalising over the option letters only (LVBench letter scores), and accuracy (correct letter first among the options). Every validation point saves val_step<N>.pt (never overwritten). Modes: smoke, valcache, train."""
import os, sys, json, time, math, random, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='train'); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--init', default='results/r104/warm/final.pt'); ap.add_argument('--out', default='results/r106/train'); ap.add_argument('--qper', type=int, default=22)
ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--epochs', type=int, default=1); ap.add_argument('--val_every', type=int, default=50); ap.add_argument('--seed', type=int, default=106); ap.add_argument('--dn', default='auto'); ap.add_argument('--minq', type=int, default=10); ap.add_argument('--tag', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m106lib import *
OUT = f'{B}/{args.out}'; VC = f'{B}/results/r106/valcache'; os.makedirs(OUT, exist_ok=True); os.makedirs(VC, exist_ok=True); random.seed(args.seed); torch.manual_seed(args.seed)
TRV = [x for x in QA if x['split'] == 'train' and len(x['questions']) >= args.minq];   # videos with very few questions skipped in training (a full stream for 1 question)
VAV = [x for x in QA if x['split'] == 'val']; seed_of = lambda x: int(hashlib.md5(x['vid'].encode()).hexdigest()[:6], 16)
import hashlib
GPU = torch.cuda.get_device_name(0)
if args.dn == 'auto': args.dn = 'torch' if 'H100' in GPU else 'fla'   # H100: fla/Triton backward fails there -> torch DeltaNet for passes with grad
proj = load_proj100(f'{B}/{args.init}'); print('DeltaNet backend for grad passes', args.dn, 'mode', args.mode, 'init', args.init, 'gpu', torch.cuda.get_device_name(0), flush=True)
def wsave(path): torch.save(dict({k: v.detach().to(torch.bfloat16).cpu() for k, v in proj.state_dict().items()}, VIS_RMS=torch.tensor(proj.scale)), path)
def train_chunk(R1, qs, step=True, keep=False):
    soft = proj(R1['W']); sd = soft.detach(); t0 = time.time()
    K_, V_, G = section_of(R1, sd); RK = {li: K_[li].requires_grad_(True) for li in FULL}; RV = {li: V_[li].requires_grad_(True) for li in FULL}; tw = time.time() - t0
    ls = []; acc = []; lce = []; t0 = time.time()
    for q in qs:
        set_dn(args.dn); ce, sc = qa_read(R1['cache'], R1['mp'], q, *sec_mean(RK, RV, G)); (ce / len(qs)).backward(); set_dn('fla'); ls.append((q['fmt'], float(ce)))
        if sc is not None: acc.append(int(int(sc.argmax()) == q['gt'])); lce.append(float(-sc.detach().log_softmax(-1)[q['gt']]))
    tr = time.time() - t0; t0 = time.time(); sl = sd.clone().requires_grad_(True); set_dn(args.dn); recompute_writes(R1, sl, RK, RV); set_dn('fla'); soft.backward(sl.grad); trc = time.time() - t0
    if keep: KEEP['grads'] = {n: p_.grad.detach().float().cpu().clone() for n, p_ in proj.named_parameters()}
    gn = float(torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0))
    if step: opt.step(); sched.step()
    opt.zero_grad(set_to_none=True)
    mc = [l for f, l in ls if f == 'mc']; oe = [l for f, l in ls if f == 'oe']
    return dict(loss=float(np.mean([l for _, l in ls])), ce_mc=float(np.mean(mc)) if mc else None, ce_oe=float(np.mean(oe)) if oe else None, acc_mc=float(np.mean(acc)) if acc else None, ce_mc_letters=float(np.mean(lce)) if lce else None,
                nq=len(qs), gn=gn, sec=dict(writes=round(tw, 1), reads=round(tr, 1), recompute=round(trc, 1)))
def mcrec(ce, sc, q): return (int(int(sc.argmax()) == q['gt']), float(ce), float(-sc.log_softmax(-1)[q['gt']]))
@torch.no_grad()
def val_video(x, R1, Wother):
    proj.eval(); so, sx = proj(R1['W']), proj(Wother); Ko, Vo, G = section_of(R1, so); Kx, Vx, _ = section_of(R1, sx); Eo = sec_mean(Ko, Vo, G); Ex = sec_mean(Kx, Vx, G)
    full = {li: (R1['cache'].layers[li].keys, R1['cache'].layers[li].values) for li in FULL}; MK = masked_kv(R1['cache'], R1['lay']); c0 = cache_from(R1['C0'])
    res = {k: [] for k in ('own', 'other', 'none', 'masked_own', 'masked_other', 'qonly')}; oe = {k: [] for k in ('own', 'other', 'none')}
    for q in x['questions']:
        if q['fmt'] == 'mc':
            for k, E in (('own', Eo), ('other', Ex), ('none', None)): res[k].append(mcrec(*qa_read(R1['cache'], R1['mp'], q, *(E or (None, None))), q))
            set_kv(R1['cache'], MK); res['masked_own'].append(mcrec(*qa_read(R1['cache'], R1['mp'], q, *Eo), q)); res['masked_other'].append(mcrec(*qa_read(R1['cache'], R1['mp'], q, *Ex), q)); set_kv(R1['cache'], full)
            res['qonly'].append(mcrec(*qa_read(c0, R1['mp'], q), q))
        else:
            for k, E in (('own', Eo), ('other', Ex), ('none', None)): ce, _ = qa_read(R1['cache'], R1['mp'], q, *(E or (None, None))); oe[k].append(float(ce))
    proj.train(); return res, oe
def validate(tag):
    t0 = time.time(); wsave(f'{OUT}/val_{tag}.pt'); R = {k: [] for k in ('own', 'other', 'none', 'masked_own', 'masked_other', 'qonly')}; O = {k: [] for k in ('own', 'other', 'none')}; per = {}
    for j, x in enumerate(VAV):
        u = VAV[(j + 1) % len(VAV)]; R1 = load_valcache(f"{VC}/{x['vid']}.pt", x); Wu = torch.from_numpy(np.load(f"{TD6}/{u['vid']}.npz")['tile'].astype(np.float32)).to(DEV)
        Wx = Wu[torch.arange(R1['nT']) % len(Wu)]; res, oe = val_video(x, R1, Wx); per[x['vid']] = {k: int(sum(a for a, _, _ in v)) for k, v in res.items()}
        for k in R: R[k] += res[k]
        for k in O: O[k] += oe[k]
        del R1; torch.cuda.empty_cache()
    r = dict(tag=tag, gpu=GPU, job=os.environ.get('SLURM_JOB_ID'), node=os.environ.get('SLURMD_NODENAME'), n_mc=len(R['own']), right={k: int(sum(a for a, _, _ in v)) for k, v in R.items()}, acc={k: round(float(np.mean([a for a, _, _ in v])), 4) for k, v in R.items()},
             ce_mc_fullvocab={k: round(float(np.mean([b for _, b, _ in v])), 4) for k, v in R.items()}, ce_mc_letters={k: round(float(np.mean([c for _, _, c in v])), 4) for k, v in R.items()}, n_oe=len(O['own']), ce_oe={k: round(float(np.mean(v)), 4) for k, v in O.items()}, per_video=per, sec=round(time.time() - t0))
    print('VAL', json.dumps(r), flush=True); open(f'{OUT}/val.jsonl', 'a').write(json.dumps(r) + '\n'); return r
if args.mode == 'valcache':
    for x in VAV[args.part::args.nparts]:
        if os.path.exists(f"{VC}/{x['vid']}.pt"): continue
        t0 = time.time(); R1 = stream_full(x, decode_video(x), seed_of(x)); save_valcache(R1, f"{VC}/{x['vid']}.pt"); print('VALCACHE', x['vid'], x['nC'], R1['info'], 'sec', round(time.time() - t0), flush=True); del R1; torch.cuda.empty_cache()
    print('ALL_DONE', flush=True); sys.exit(0)
NUPD = args.epochs * sum(math.ceil(len(x['questions']) / args.qper) for x in TRV)
opt = torch.optim.AdamW(proj.parameters(), lr=args.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, NUPD))))))
KEEP = {}
if args.mode == 'dncheck':
    x = min(TRV, key=lambda x: x['nC']); R1 = stream_full(x, decode_video(x), seed_of(x)); qs = random.Random(0).sample(x['questions'], args.qper)
    for m_ in proj.modules():
        if isinstance(m_, nn.Dropout): m_.p = 0.0
    out = dict(gpu=torch.cuda.get_device_name(0))
    for b in ('fla', 'torch'):
        with torch.no_grad():
            set_dn(b); so = proj(R1['W']); Ko, Vo, G = section_of(R1, so); out[f'loss_nograd_{b}'] = [float(qa_read(R1['cache'], R1['mp'], q, *sec_mean(Ko, Vo, G))[0]) for q in qs]; set_dn('fla')
        if b == 'fla' and 'H100' in out['gpu']: continue
        args.dn = b; r = train_chunk(R1, qs, step=False, keep=True); out[f'loss_{b}'] = r['loss']; out[f'grads_{b}'] = KEEP['grads']; out[f'sec_{b}'] = r['sec']
    torch.save(out, f"{OUT}/dncheck_{args.tag}.pt"); print('DNCHECK', {k: (v if not isinstance(v, dict) or k.startswith('sec') else '...') for k, v in out.items() if not k.startswith('loss_nograd')}, flush=True)
    print('ALL_DONE', flush=True); sys.exit(0)
if args.mode == 'smoke':
    x = min(TRV, key=lambda x: x['nC']); pairs = decode_video(x); proj.eval()
    with torch.no_grad(): sd = proj(R1W := torch.from_numpy(np.load(f"{TD6}/{x['vid']}.npz")['tile'].astype(np.float32)).to(DEV))
    RAW = {}
    def hook_extra(k, cache, ts_):   # evaluation path (m104e): write in the live stream, cut out, DeltaNet restored
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; p = (maxpos(R0S['S'], k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in ts_:
            lm(inputs_embeds=torch.cat([EV[:1], sd[t], EV[1:]])[None], position_ids=p, past_key_values=cache, use_cache=True)
            RAW[t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
            for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
            set_lin(cache, st_lin)
    class _H: pass
    R0S = {}
    Bc = build_inp_pairs(pairs); R0S['S'] = build_gpu(Bc)
    t0 = time.time(); R1 = stream_full(x, pairs, seed_of(x), hook_extra=hook_extra); print('stream', R1['info'], 'sec', round(time.time() - t0, 1), 'nT', R1['nT'], 'snap GB', round(sum(a.numel() * a.element_size() for sn in {id(v): v for v in R1['SNAP'].values()}.values() for kv in list(sn['kv'].values()) + list(sn['lin'].values()) for a in kv) / 1e9, 2), flush=True)
    CH = {}
    with torch.no_grad():
        Ke = {li: torch.cat([RAW[t][li][0] for t in range(R1['nT'])]) for li in FULL}; Ve = {li: torch.cat([RAW[t][li][1] for t in range(R1['nT'])]) for li in FULL}
        Kt, Vt, G = section_of(R1, sd); Ee = sec_mean(Ke, Ve, G)[0]; Et = sec_mean(Kt, Vt, G)[0]
        CH['segment_kv_bitwise_train_vs_eval'] = all(torch.equal(Ke[li], Kt[li]) and torch.equal(Ve[li], Vt[li]) for li in FULL)
        CH['section_bitwise_train_vs_eval'] = all(torch.equal(Ee[li][0], Et[li][0]) and torch.equal(Ee[li][1], Et[li][1]) for li in FULL)
        q4 = [q for q in x['questions'] if q['fmt'] == 'mc' and len(q['options']) == 4][:3]
        CH['mc_prompt_equals_lvbench_suffix'] = all(prompt_ids(q)[0] == suffix(dict(question=q['question'], options=q['options']), post_q).tolist() for q in q4)
        d1 = []
        for q in q4:
            a = qpass(R1['cache'], R1['mp'], suffix(dict(question=q['question'], options=q['options']), post_q), *sec_mean(Ke, Ve, G), lens=False, scorer=lscore)[0]
            _, sc = qa_read(R1['cache'], R1['mp'], q, *sec_mean(Kt, Vt, G)); d1.append(float((a[:4] - sc[:4]).abs().max()))
        CH['letter_scores_lvbench_qpass_vs_training_read_maxabs'] = max(d1)
    print('CHECK', json.dumps(CH), flush=True)
    proj.train(); qs = random.Random(0).sample(x['questions'], args.qper)
    for u in range(3):
        r = train_chunk(R1, qs); print('SMOKE_UPDATE', u + 1, json.dumps(r), flush=True)
    with torch.no_grad(): r = train_chunk(R1, qs, step=False) if False else None
    proj.eval()
    with torch.no_grad():
        so = proj(R1['W']); Ko, Vo, G = section_of(R1, so); ls = [float(qa_read(R1['cache'], R1['mp'], q, *sec_mean(Ko, Vo, G))[0]) for q in qs]
    print('SMOKE_LOSS_AFTER_3', round(float(np.mean(ls)), 4), flush=True)
    vx = VAV[0]; t0 = time.time(); R2 = stream_full(vx, decode_video(vx), seed_of(vx)); save_valcache(R2, f'{OUT}/vc_smoke.pt'); ts = time.time() - t0
    L2 = load_valcache(f'{OUT}/vc_smoke.pt', vx)
    CH2 = dict(valcache_end_kv_bitwise=all(torch.equal(L2['cache'].layers[li].keys, R2['cache'].layers[li].keys) for li in FULL),
               valcache_lin_bitwise=all(torch.equal(a[0], b[0]) for a, b in zip(lin_states(L2['cache']).values(), lin_states(R2['cache']).values())), sec_stream_and_save=round(ts), file_GB=round(os.path.getsize(f'{OUT}/vc_smoke.pt') / 1e9, 2))
    with torch.no_grad():
        a = qa_read(R2['cache'], R2['mp'], vx['questions'][0])[0]; b = qa_read(L2['cache'], L2['mp'], vx['questions'][0])[0]; CH2['read_after_load_equal'] = float(a) == float(b)
    t0 = time.time(); res, oe = val_video(vx, L2, L2['W'][torch.arange(L2['nT']) % len(L2['W'])].flip(0)); CH2['val_one_video_sec'] = round(time.time() - t0); CH2['val_mc_right'] = {k: int(sum(a for a, _, _ in v)) for k, v in res.items()}; CH2['n_mc'] = len(res['own'])
    print('CHECK2', json.dumps(CH2), 'GB peak', round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True); os.remove(f'{OUT}/vc_smoke.pt'); print('ALL_DONE', flush=True); sys.exit(0)
# ---------------- train
SP = f'{OUT}/state.pt'; upd = 0; done = []; ep0 = 0
if os.path.exists(SP):
    st = torch.load(SP, map_location='cpu', weights_only=False); proj.load_state_dict(st['proj']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    upd, done, ep0 = st['upd'], st['done'], st['ep']; random.setstate(st['py']); torch.set_rng_state(st['cpu']); print('RESUMED upd', upd, 'videos done this epoch', len(done), flush=True)
proj.train(); print('train videos', len(TRV), 'updates planned', NUPD, 'qper', args.qper, flush=True)
if upd == 0 and not os.path.exists(f'{OUT}/val_step0.pt'): validate('step0')
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); t00 = time.time()
for ep in range(ep0, args.epochs):
    order = list(TRV); random.Random(args.seed + ep).shuffle(order); order = [x for x in order if x['vid'] not in done]
    fut = EX.submit(decode_video, order[0]) if order else None
    for j, x in enumerate(order):
        pairs = fut.result()
        if j + 1 < len(order): fut = EX.submit(decode_video, order[j + 1])
        t0 = time.time(); R1 = stream_full(x, pairs, seed_of(x)); del pairs; ts = time.time() - t0
        qs = list(x['questions']); random.Random(args.seed * 1000 + ep * 100 + j).shuffle(qs)
        for c0_ in range(0, len(qs), args.qper):
            r = train_chunk(R1, qs[c0_:c0_ + args.qper]); upd += 1
            r.update(upd=upd, ep=ep, vid=x['vid'], gpu=GPU, dn=args.dn, job=os.environ.get('SLURM_JOB_ID'), nC=x['nC'], lr=sched.get_last_lr()[0], sec_stream=round(ts, 1), el=round(time.time() - t00)); print('UPD', json.dumps(r), flush=True); open(f'{OUT}/log.jsonl', 'a').write(json.dumps(r) + '\n')
            if upd % args.val_every == 0: validate(f'step{upd}')
        done.append(x['vid']); del R1; torch.cuda.empty_cache()
        torch.save(dict(proj=proj.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), upd=upd, done=done, ep=ep, py=random.getstate(), cpu=torch.get_rng_state()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    done = []
if not os.path.exists(f'{OUT}/val_step{upd}.pt'): validate(f'step{upd}')
wsave(f'{OUT}/final.pt'); print('ALL_DONE', flush=True)
