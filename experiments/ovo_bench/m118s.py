"""ovo-118 fragility of the single-segment read: how far do the letter scores move when the segment K/V change by about 1%?
Same 20 questions as results/r118/diag_checks.json (LVBI[::32][:10] + VALI[::21][:10]), original option order, reads one by one with m117's
reference functions. For each checkpoint (--ckpts, comma separated; 'step0' = ovo-104 projector, LoRA B = 0):
 (i) Gaussian noise added to every segment key and value tensor of every full-attention layer, scaled so that ||noise|| / ||tensor|| = --rel (0.01),
     5 seeds; (ii) the K/V written in one batched call (m117 writeB, own + other together) used in place of the K/V written one by one
     (a real rounding-level change; its relative size is reported). Reported: letter-score shift (max over letters) and changed choices,
     for the own segment(s) and the other video's segment(s); question-only reads have no segment entries and are not perturbed.
Uses m118.py as a library (exec with --mode lib; nothing in it runs)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); _a = sys.argv[1:]; CK = _a[_a.index('--ckpts') + 1].split(','); REL = float(_a[_a.index('--rel') + 1]) if '--rel' in _a else 0.01
sys.argv = ['m118.py', '--mode', 'lib']; __file__ = f'{HERE}/m118.py'
exec(compile(open(f'{HERE}/m118.py').read(), f'{HERE}/m118.py', 'exec'), globals())
its = LVBI[::32][:10] + VALI[::21][:10]; OUTS = {}
def noisy(E, seed):
    g = torch.Generator(device='cpu').manual_seed(seed); o = {}
    for li in FULL:
        t = []
        for T in E[li]:
            z = torch.randn(T.shape, generator=g).to(DEV).float(); t.append((T.float() + z * (REL * T.float().norm() / z.norm())).to(T.dtype))
        o[li] = tuple(t)
    return o
def reld(Ea, Eb): return float(np.mean([float((Ea[li][w].float() - Eb[li][w].float()).norm() / Ea[li][w].float().norm()) for li in FULL for w in (0, 1)]))
with torch.no_grad():
    for path in CK:
        tag = 'step0' if path == 'step0' else path.split('/')[-2] + '_' + path.split('/')[-1].replace('.pt', ''); proj = load_ck(path); R_ = {w: dict(g_shift=[], g_flip=0, g_n=0, b_shift=[], b_flip=0, b_n=0, b_rel=[], right=0) for w in ('own', 'other')}
        for it in its:
            S_ = it['set']; x = it['x']; ns = len(it['segs']); mpS = QMP + GWS * ns; so, sx = proj(torch.from_numpy(it['Wo']).to(DEV)), proj(torch.from_numpy(it['Wx']).to(DEV))
            E1 = dict(own=catw([write1(so[j], j, True) for j in range(ns)]), other=catw([write1(sx[j], j, True) for j in range(ns)]))
            K = writeB(torch.cat([so, sx]), list(range(ns)) * 2, True); EB = dict(own=seq_of(K, list(range(ns))), other=seq_of(K, list(range(ns, 2 * ns))))
            for w in ('own', 'other'):
                ref = np.array(read1(S_, x, 0, mpS, E1[w], {})); R_[w]['right'] += int(int(ref.argmax()) == it['gt'])
                for sd in range(5):
                    a = np.array(read1(S_, x, 0, mpS, noisy(E1[w], 1000 * sd + 7), {})); R_[w]['g_shift'].append(float(np.abs(a - ref).max())); R_[w]['g_flip'] += int(a.argmax() != ref.argmax()); R_[w]['g_n'] += 1
                a = np.array(read1(S_, x, 0, mpS, EB[w], {})); R_[w]['b_shift'].append(float(np.abs(a - ref).max())); R_[w]['b_flip'] += int(a.argmax() != ref.argmax()); R_[w]['b_n'] += 1; R_[w]['b_rel'].append(reld(E1[w], EB[w]))
        OUTS[tag] = {w: dict(right_of_20=v['right'], noise_rel=REL, noise_reads=v['g_n'], noise_shift_mean=float(np.mean(v['g_shift'])), noise_shift_median=float(np.median(v['g_shift'])), noise_shift_max=float(np.max(v['g_shift'])), noise_choice_changed=v['g_flip'],
                             batchwrite_rel=float(np.mean(v['b_rel'])), batchwrite_reads=v['b_n'], batchwrite_shift_mean=float(np.mean(v['b_shift'])), batchwrite_shift_max=float(np.max(v['b_shift'])), batchwrite_choice_changed=v['b_flip']) for w, v in R_.items()}
        print('SENS', tag, json.dumps(OUTS[tag]), flush=True)
json.dump(dict(gpu=GPU, job=JOB, questions=len(its), res=OUTS), open(f'{R18}/sens.json', 'w'), indent=1); print('SENS_DONE', flush=True)
