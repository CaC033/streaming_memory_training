"""ovo-148 (official open-source write side, replaces the cancelled ovo-146): m146.py plus the ovo-147 videos. Training questions = ovo-126 2,221 + ovo-133 3,824 +
the ovo-147 questions on the YouTube-recovered ActivityNet / YouCook2 videos (results/r147/data/streams_train147.json, tiles results/r147/tiles, question rows
results/r147/data/qa147.json merged into QF). Everything else = m146.py (T002 projector frozen, ovo-126 LoRA recipe, 1,000 x 16, seed 118, final step).
m146 docstring follows.
"""
"""ovo-146 (official open-source write side): m133.py (ovo-133) verbatim except the frozen projector = results/r135/returns/T002/stage1/final.pt
(T002 / ovo-135 full-Vript stage-1 projector) instead of results/r125/B2/final.pt; outputs in results/r146. Training data = ovo-133's 6,045
questions (data and tiles still read from results/r133). Original m133 docstring follows."""
"""ovo-133: the ovo-126 LoRA recipe (m126.py -> m118 snapshot train('L')) with ONE change: the training questions.
Setup = ovo-126 exactly: frozen projector results/r135/returns/T002/stage1/final.pt (eval mode); rank-16 K/V LoRA (6 full-attention layers) active only in the
segment writes, A re-initialised (seed 110), B = 0; 1,000 updates x 16; loss = CE(correct letter | own evidence segment(s)) + 1.0 *
KL(question-only || other training video's segments); AdamW lr 1e-4 wd 0.01, warm-up 10, cosine to 0.1x, clip 1.0; seed 118; validation monitor
(209 questions) every 100 updates with val_step<N>.pt. The m118 code is exec'd unchanged from results/r133/m118_snapshot.py (= results/r126/m118_snapshot.py).
Change: train_items() reads data/vmt/streams_train_askall.json + streams_train_extra.json (the ovo-126 2,221 questions, unchanged) PLUS
results/r133/data/streams_train133.json (m133streams.py: same stream / askall / ambiguity rule on the 1,384 newly encoded ActivityNet / YouCook2
training videos); tiles of the new videos come from results/r133/tiles (m133w.py = m111w.py with only the output directory changed). The negative
pool (other training video) is every video of all these streams, as in m118. Everything else is m118 / m126.
--mode smoke: data counts; LoRA B = 0 and switched on in the writes vs the no-LoRA reference read (m117 run_q batched=False) on 12 questions,
bitwise; 5 training steps on the new data (no files).
--mode train: as m126 train. --mode eval: system a133 = B2 + results/r148/L/final.pt (plus a133_best if a validation checkpoint beats the final by
>= 5), LVBench 314 and validation 209, every question one read at a time, 4 cyclic option orders (m118 eval_single), question-only read once."""
import os, sys, json, shutil, argparse, filecmp
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--steps', type=int, default=1000); ap1.add_argument('--smoke_steps', type=int, default=5); AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r148'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/results/r126/m118_snapshot.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
SAME126 = filecmp.cmp(SN, f'{HERE}/results/r126/m118_snapshot.py', shallow=False)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r148', '--steps', str(AD.steps)]; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
SAME117 = filecmp.cmp(f'{OD}/m117_defs_snapshot.py', f'{HERE}/results/r126/m117_defs_snapshot.py', shallow=False)
NODE = os.environ.get('SLURMD_NODENAME', ''); PB2 = f'{B}/results/r135/returns/T002/stage1/final.pt'; NEWS = f'{B}/results/r133/data/streams_train133.json'; T133 = f'{B}/results/r133/tiles'; NEWS147 = f'{B}/results/r147/data/streams_train147.json'; T147 = f'{B}/results/r147/tiles'
QF.update({x['id']: x for x in json.load(open(f'{B}/results/r147/data/qa147.json'))})
_tiles0 = tiles
def tiles(pc):
    p = f"{T133}/{pc['stem']}.npz"
    if pc['source'] != 'Panda-70M' and os.path.exists(p): z = np.load(p); return z['tile'].astype(np.float32)[:pc['nseg']]
    p = f"{T147}/{pc['stem']}.npz"
    if pc['source'] != 'Panda-70M' and os.path.exists(p): z = np.load(p); return z['tile'].astype(np.float32)[:pc['nseg']]
    return _tiles0(pc)
def train_items(new=True):
    """= m118 train_items with the new streams appended (new=False -> exactly m118's)."""
    TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); n_old = len(TS)
    if new: TS = TS + json.load(open(NEWS)) + json.load(open(NEWS147))
    seen = {}; STW = {}
    for si, s in enumerate(TS):
        for pc in s['pieces']:
            if pc['stem'] not in STW or pc['nseg'] > len(STW[pc['stem']]): STW[pc['stem']] = tiles(pc)
        for q in s['qs']:
            if q['fmt'] != 'mc': continue
            if q['id'] not in seen or (q.get('is_target', 1) == 1 and seen[q['id']][1].get('is_target', 1) != 1): seen[q['id']] = (si, q)
    out = []; WC = {}
    for i in sorted(seen):
        si, q = seen[i]; s = TS[si]
        if si not in WC: WC[si] = W_of(s)
        W = WC[si]; ix, ntot = evsel(sorted(set(q['ev_segs']))); x = QF[i]; stem = q.get('stem', s['target'])
        out.append(dict(id=i, x=x, stem=stem, gt=int(x['gt']), n=len(x['options']), Wo=W[ix], n_ev=ntot, new=int(si >= n_old)))
    leak = sorted(set(STW) & VAL_STEMS); qleak = [o['id'] for o in out if o['stem'] in VAL_STEMS]
    for st in leak: STW.pop(st)
    out = [o for o in out if o['stem'] not in VAL_STEMS]; C = __import__('collections').Counter
    return out, STW, dict(train_questions=len(out), old_questions=sum(1 - o['new'] for o in out), new_questions=sum(o['new'] for o in out), train_videos=len({o['stem'] for o in out}), neg_pool_videos=len(STW),
                          pool_videos_removed_val=len(leak), questions_removed_val=len(qleak), epochs_1000x16=round(16000 / max(1, len(out)), 2),
                          by_source=dict(C(QF[o['id']]['source'] for o in out)), n_ev=dict(sorted(C(len(o['Wo']) for o in out).items())), n_opt=dict(sorted(C(o['n'] for o in out).items())))
def pdiff(p, q): return float(max((a.detach().float() - b.detach().float()).abs().max() for a, b in zip(p.parameters(), q.parameters())))
if AD.mode == 'smoke':
    CH = dict(job=JOB, node=NODE, gpu=GPU, m118_snapshot_equals_r126=SAME126, m117_defs_equals_r126=SAME117)
    TR0, _, info0 = train_items(new=False); ids126 = None; c126 = json.load(open(f'{B}/results/r126/checks_train.json'))['data']
    CH['old_only_equals_ovo126_data_info'] = bool(info0['train_questions'] == c126['train_questions'] and {str(k): v for k, v in info0['n_ev'].items()} == c126['n_ev'] and info0['neg_pool_videos'] == c126['neg_pool_videos'])
    TR, STW, info = train_items(); CH['data'] = info; print('DATA', json.dumps(info), flush=True)
    CH['old_items_identical'] = all(a['id'] == b['id'] and np.array_equal(a['Wo'], b['Wo']) for a, b in zip(TR0, [o for o in TR if not o['new']]))
    PROJ['P1'] = load_proj100(PB2).eval(); P1 = PROJ['P1']; lora_reinit(); CH['loraB_absmax_after_reinit'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    its = LVBI[::53][:6] + VALI[::35][:6]; mx = 0.0; fl = 0; nr = 0
    for it in its:
        ref = run_q(it, batched=False); mine = eval_single(it, P1, allk=True, none=True)
        for k in mine:
            ka = k if k.startswith('none') else 'P1:' + k; nr += 1; mx = max(mx, max(abs(p - q) for p, q in zip(ref[ka], mine[k]))); fl += int(np.argmax(ref[ka]) != np.argmax(mine[k]))
    CH['loraB0_on_vs_no_lora'] = dict(questions=len(its), reads=nr, max_letter_diff=mx, choice_differs=fl); print('CHECK1', json.dumps(CH['loraB0_on_vs_no_lora']), flush=True)
    NEWI = [i for i, o in enumerate(TR) if o['new']]; import random as _r; sub = [TR[i] for i in _r.Random(0).sample(NEWI, 16 * AD.smoke_steps)]
    t0 = time.time(); train('L', AD.smoke_steps, f'{OD}/smoke', sub, STW, smoke=True); CH['smoke_steps'] = AD.smoke_steps; CH['smoke_sec'] = round(time.time() - t0, 1)
    CH['loraB_absmax_after_smoke'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values()); CH['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    json.dump(CH, open(f'{OD}/smoke_checks.json', 'w'), indent=1); print('SMOKE_DONE', json.dumps({k: v for k, v in CH.items() if k != 'data'}), flush=True)
elif AD.mode == 'train':
    TR, STW, info = train_items(); old = PROJ['P1']; PROJ['P1'] = load_proj100(PB2).eval(); ref = load_proj100(PB2).eval(); json.dump(info, open(f'{OD}/data_info.json', 'w'), indent=1)
    CH = dict(job=JOB, node=NODE, gpu=GPU, data=info, projector=PB2, projector_maxdiff_vs_ovo104=pdiff(PROJ['P1'], old), m118_snapshot_equals_r126=SAME126, m117_defs_equals_r126=SAME117); print('CHECK', json.dumps(CH), flush=True)
    proj = train('L', AD.steps, f'{OD}/L', TR, STW); CH['projector_maxdiff_after_training_vs_b2_file'] = pdiff(proj, ref); CH['loraB_absmax'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    torch.save(dict(arm='L', step=AD.steps, lora=LZ.state(), VIS_RMS=float(proj.scale), projector='results/r135/returns/T002/stage1/final.pt'), f'{OD}/L/final.pt'); json.dump(CH, open(f'{OD}/checks_train.json', 'w'), indent=1); print('TRAIN_DONE', json.dumps({k: v for k, v in CH.items() if k != 'data'}), flush=True)
elif AD.mode == 'eval':
    V = {}
    for r in map(json.loads, open(f'{OD}/L/val.jsonl')): V[r['step']] = r
    best = max((s for s in V if s > 0), key=lambda s: (V[s]['own'], s)); SYS = [('a148', PB2, 'results/r148/L/final.pt')]
    if V[best]['own'] - V[AD.steps]['own'] >= 5: SYS.append(('a148_best', PB2, f'results/r148/L/val_step{best}.pt'))
    json.dump(dict(best_step=best, best_own=V[best]['own'], final_own=V[AD.steps]['own'], extra_row=len(SYS) == 2), open(f'{OD}/selected.json', 'w')); NONEC = {}
    with torch.no_grad():
        for name, pp, lp in SYS:
            proj = load_proj100(pp).eval(); lora_reinit(); st = torch.load(f'{B}/{lp}', map_location='cpu', weights_only=False); nt = LZ.load(st['lora']); print('SYSTEM', name, pp, lp, 'step', st['step'], 'lora tensors', nt, flush=True)
            for S_, items in (('lvb', LVBI), ('val', VALI)):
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
print('ALL_DONE148', flush=True)

