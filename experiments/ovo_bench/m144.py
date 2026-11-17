"""ovo-144: the ovo-126 LoRA recipe (m126.py -> m118 snapshot train('L'), as ovo-133 m133.py) with ONE change: the training questions are the
ovo-143 long-video questions (VideoMarathon Panda-70M multiple choice on 201 long YouTube videos, data/panda300/qa143.json, WeMM 30-s segments
results/r143/tiles/<yid>.npz). Split = ovo-143's (held-out = the 175 questions in results/r143/new/last/ranks.json qs['sel'], by video; fit = the
other 1,515). No WeMM ambiguity filter (ovo-126's streams had one; 747 of 1,690 pass it). Evidence segments = ovo-143 rule: segments overlapping
(ev_a, min(ev_b, nC)) (start < b and end > a), more than 8 -> 8 evenly (m117 evsel). Videos in the VideoMarathon validation streams or in qsel51
(LVBench 20) are skipped (ovo-143: 1 video, 17 questions).
Setup = ovo-126 exactly: frozen projector results/r125/B2/final.pt (eval mode); rank-16 K/V LoRA (6 full-attention layers) active only in the
segment writes, A re-initialised (seed 110), B = 0; 1,000 updates x 16; loss = CE(correct letter | own evidence segment(s)) + 1.0 *
KL(question-only || another training video's segments, same count, random start), question-only = no segment entries (no grad, same step);
AdamW lr 1e-4 wd 0.01, warm-up 10, cosine to 0.1x, clip 1.0; seed 118; validation every 100 updates with val_step<N>.pt and state.pt (resume).
Negative pool = the fit videos only (held-out videos never enter training). Validation monitor: the 175 held-out questions (val.jsonl; other = the
next held-out video, same relative position, same count, as the m117 rules) AND the VideoMarathon validation 209 (val209.jsonl, as ovo-126's curve).
--mode smoke: data counts (asserted), LoRA B = 0 on vs no-LoRA reference read on 12 questions (bitwise, asserted), then the first 5 real
training updates (same order / batches as --mode train) with step-0 validation, written to results/r144/smoke (no checkpoint used later).
--mode train: as m126/m133 train. --mode eval --sets lvb|val: system a144 = B2 + results/r144/L/final.pt (plus a144_best if a held-out validation
checkpoint beats the final by >= 5), LVBench 314 / validation 209, one read at a time, all cyclic option orders, question-only read once.
The m118 code is exec'd unchanged from results/r144/m118_snapshot.py (= results/r126/m118_snapshot.py)."""
import os, sys, json, shutil, argparse, filecmp
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--steps', type=int, default=1000); ap1.add_argument('--smoke_steps', type=int, default=5); ap1.add_argument('--sets', default='lvb:val'); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r144'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/results/r126/m118_snapshot.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
SAME126 = filecmp.cmp(SN, f'{HERE}/results/r126/m118_snapshot.py', shallow=False)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r144', '--steps', str(AD.steps)]; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
SAME117 = filecmp.cmp(f'{OD}/m117_defs_snapshot.py', f'{HERE}/results/r126/m117_defs_snapshot.py', shallow=False)
NODE = os.environ.get('SLURMD_NODENAME', ''); PB2 = f'{B}/results/r125/B2/final.pt'; T143 = f'{B}/results/r143/tiles'
import collections as _C
def new_data():
    """-> fit items (m118 train item format), held-out items (m117 val item format), STW = {fit yid: all segment vectors}, info."""
    QV = {}
    for x in json.load(open(f'{B}/data/panda300/qa143.json')): QV.setdefault(x['yid'], []).append(x)
    SEL = {q['qid'] for q in json.load(open(f'{B}/results/r143/new/last/ranks.json'))['qs']['sel']}; info = _C.Counter(); LVY = set(VALL); VID = {}
    for y in sorted(QV):
        ft = f'{T143}/{y}.npz'
        if not os.path.exists(ft): info['videos_without_tiles'] += 1; info['questions_without_tiles'] += len(QV[y]); continue
        if y in VAL_STEMS or y in LVY: info['videos_in_val_or_lvbench_skipped'] += 1; info['questions_in_val_or_lvbench_skipped'] += len(QV[y]); continue
        z = np.load(ft); W = z['tile'].astype(np.float32); sp = np.array(z['tiles'], float); nC = int(z['nC']); assert sp[-1, 1] == nC, (y, nC); VID[y] = (W, sp, nC)
    FIT, HOLD = [], []
    for y in sorted(VID):
        W, sp, nC = VID[y]
        for x in QV[y]:
            if x['ev'][0] >= nC: info['evidence_after_end'] += 1; continue
            a, b = x['ev'][0], min(x['ev'][1], nC); hit = np.where((sp[:, 0] < b) & (sp[:, 1] > a))[0].tolist()
            if not hit: hit = [int(np.argmin(np.abs(sp.mean(1) - (a + b) / 2)))]; info['no_overlap_nearest'] += 1
            ix, ntot = evsel(hit); xx = dict(x, ev=[a, b]); n = len(x['options'])
            d = dict(id=x['id'], x=xx, stem=y, gt=int(x['gt']), n=n, Wo=W[ix], n_ev=ntot, segs=ix, nT=len(W))
            (HOLD if x['id'] in SEL else FIT).append(d)
    hy = sorted({d['stem'] for d in HOLD}); fy = sorted({d['stem'] for d in FIT}); assert not set(hy) & set(fy)
    VI = []
    for d in HOLD:
        u = hy[(hy.index(d['stem']) + 1) % len(hy)]; Wu = VID[u][0]; io = [min(int(t * len(Wu) / d['nT']), len(Wu) - 1) for t in d['segs']]
        VI.append(dict(set='val', id=d['id'], video=d['stem'], other=u, stem=d['stem'], task=d['x']['type'], gt=d['gt'], n_opt=d['n'], x=d['x'], segs=d['segs'], segs_other=io, n_ev=d['n_ev'], Wo=d['Wo'], Wx=Wu[io], nT=d['nT']))
    TR = [dict(id=d['id'], x=d['x'], stem=d['stem'], gt=d['gt'], n=d['n'], Wo=d['Wo'], n_ev=d['n_ev']) for d in FIT]; STW = {y: VID[y][0] for y in fy}
    info = dict(info); info.update(dict(fit_questions=len(TR), fit_videos=len(fy), heldout_questions=len(VI), heldout_videos=len(hy), neg_pool_videos=len(STW), sel_ids_in_ranks=len(SEL), sel_ids_found=sum(1 for d in HOLD),
                     epochs_1000x16=round(16000 / max(1, len(TR)), 2), n_ev=dict(sorted(_C.Counter(len(o['Wo']) for o in TR).items())), n_ev_total=dict(sorted(_C.Counter(o['n_ev'] for o in TR).items())),
                     n_opt=dict(sorted(_C.Counter(o['n'] for o in TR).items())), gt=dict(sorted(_C.Counter(o['gt'] for o in TR).items())), heldout_n_opt=dict(sorted(_C.Counter(o['n_opt'] for o in VI).items()))))
    return TR, VI, STW, dict(info)
_validate0 = validate
def validate(step, proj, OUTD, items=None):
    """held-out 175 -> OUTD/val.jsonl (the training validation set); VideoMarathon validation 209 -> OUTD/val209.jsonl (ovo-126's curve)."""
    r = _validate0(step, proj, None, HOLD); r['set'] = 'heldout'
    r2 = _validate0(step, proj, None, VALI); r2['set'] = 'vmval209'
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n'); open(f'{OUTD}/val209.jsonl', 'a').write(json.dumps(r2) + '\n')
    return r
def pdiff(p, q): return float(max((a.detach().float() - b.detach().float()).abs().max() for a, b in zip(p.parameters(), q.parameters())))
TR, HOLD, STW, INFO = new_data(); print('DATA', json.dumps(INFO), flush=True)
assert INFO['fit_questions'] == 1515 and INFO['heldout_questions'] == 175 and INFO['fit_videos'] + INFO['heldout_videos'] == 201, INFO
if AD.mode == 'smoke':
    CH = dict(job=JOB, node=NODE, gpu=GPU, m118_snapshot_equals_r126=SAME126, m117_defs_equals_r126=SAME117, data=INFO); assert SAME126 and SAME117
    PROJ['P1'] = load_proj100(PB2).eval(); P1 = PROJ['P1']; lora_reinit(); CH['loraB_absmax_after_reinit'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    its = LVBI[::53][:4] + VALI[::35][:4] + HOLD[::40][:4]; mx = 0.0; fl = 0; nr = 0
    for it in its:
        ref = run_q(it, batched=False); mine = eval_single(it, P1, allk=True, none=True)
        for k in mine:
            ka = k if k.startswith('none') else 'P1:' + k; nr += 1; mx = max(mx, max(abs(p - q) for p, q in zip(ref[ka], mine[k]))); fl += int(np.argmax(ref[ka]) != np.argmax(mine[k]))
    CH['loraB0_on_vs_no_lora'] = dict(questions=len(its), reads=nr, max_letter_diff=mx, choice_differs=fl); print('CHECK1', json.dumps(CH['loraB0_on_vs_no_lora']), flush=True)
    assert mx == 0.0, mx
    SD = f'{OD}/smoke'; shutil.rmtree(SD, ignore_errors=True); t0 = time.time(); train('L', AD.smoke_steps, SD, TR, STW); CH['smoke_steps'] = AD.smoke_steps; CH['smoke_sec'] = round(time.time() - t0, 1)
    CH['first_steps'] = [dict(step=r['step'], ce=r['ce'], kl=r['kl'], own=r['own']) for r in map(json.loads, open(f'{SD}/log.jsonl'))]
    CH['val_step0'] = [json.loads(l) for l in open(f'{SD}/val.jsonl')] + [json.loads(l) for l in open(f'{SD}/val209.jsonl')]
    CH['loraB_absmax_after_smoke'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values()); CH['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    json.dump(CH, open(f'{OD}/smoke_checks.json', 'w'), indent=1); print('SMOKE_DONE', json.dumps({k: v for k, v in CH.items() if k != 'data'}), flush=True)
elif AD.mode == 'train':
    old = PROJ['P1']; PROJ['P1'] = load_proj100(PB2).eval(); ref = load_proj100(PB2).eval(); json.dump(INFO, open(f'{OD}/data_info.json', 'w'), indent=1)
    CH = dict(job=JOB, node=NODE, gpu=GPU, data=INFO, projector=PB2, projector_maxdiff_vs_ovo104=pdiff(PROJ['P1'], old), m118_snapshot_equals_r126=SAME126, m117_defs_equals_r126=SAME117); print('CHECK', json.dumps(CH), flush=True)
    proj = train('L', AD.steps, f'{OD}/L', TR, STW); CH['projector_maxdiff_after_training_vs_b2_file'] = pdiff(proj, ref); CH['loraB_absmax'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    torch.save(dict(arm='L', step=AD.steps, lora=LZ.state(), VIS_RMS=float(proj.scale), projector='results/r125/B2/final.pt'), f'{OD}/L/final.pt'); json.dump(CH, open(f'{OD}/checks_train.json', 'w'), indent=1); print('TRAIN_DONE', json.dumps({k: v for k, v in CH.items() if k != 'data'}), flush=True)
elif AD.mode == 'eval':
    V = {}
    for r in map(json.loads, open(f'{OD}/L/val.jsonl')): V[r['step']] = r
    best = max((s for s in V if s > 0), key=lambda s: (V[s]['own'], s)); SYS = [('a144', PB2, 'results/r144/L/final.pt')]
    if V[best]['own'] - V[AD.steps]['own'] >= 5: SYS.append(('a144_best', PB2, f'results/r144/L/val_step{best}.pt'))
    sj = dict(best_step=best, best_own=V[best]['own'], final_own=V[AD.steps]['own'], extra_row=len(SYS) == 2, by='heldout175 original order')
    open(f'{OD}/selected.json.{os.getpid()}', 'w').write(json.dumps(sj)); os.replace(f'{OD}/selected.json.{os.getpid()}', f'{OD}/selected.json'); NONEC = {}
    SETS = [s for s in AD.sets.split(':') if s]
    with torch.no_grad():
        for name, pp, lp in SYS:
            proj = load_proj100(pp).eval(); lora_reinit(); st = torch.load(f'{B}/{lp}', map_location='cpu', weights_only=False); nt = LZ.load(st['lora']); print('SYSTEM', name, pp, lp, 'step', st['step'], 'lora tensors', nt, flush=True)
            for S_, items in (('lvb', LVBI), ('val', VALI)):
                if S_ not in SETS: continue
                fo = f'{OD}/eval/{name}_{S_}.jsonl'; t0 = time.time(); out = []
                if os.path.exists(fo): continue
                for it in items:
                    key = (S_, it['id']); LG = eval_single(it, proj, allk=True, none=key not in NONEC)
                    if key not in NONEC: NONEC[key] = {k: v for k, v in LG.items() if k.startswith('none')}
                    else: LG.update(NONEC[key])
                    out.append(qrow(it, LG))
                with open(fo + '.tmp', 'w') as f:
                    for r in out: f.write(json.dumps(r) + '\n')
                    f.write(json.dumps(dict(kind='meta', system=name, set=S_, n=len(out), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, projector=pp, lora=lp, lora_step=st['step'])) + '\n')
                os.replace(fo + '.tmp', fo); print('EVAL', name, S_, len(out), round(time.time() - t0, 1), flush=True)
print('ALL_DONE144', flush=True)

