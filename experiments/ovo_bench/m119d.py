"""ovo-119 diagnostic: why does the gated read with all gates = 0 differ from the question-only read at the same position (smoke: 2/12 identical)?
Tests, on 3 LVBench questions x 4 orders: (a) is the stored prefix DeltaNet state (ST0) changed by a single-row read through the batched cache TB
(expand(1).contiguous() aliases ST0)? (b) reference read1 before vs after such reads; (c) single-row readY without section vs read1;
(d) gated g = 0 vs ungated readY at the same position, with the state cloned for the batch-of-one case. Uses m119.py as a library (--mode lib)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m119.py', '--mode', 'lib']; __file__ = f'{HERE}/m119.py'
exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())
D = dict(gpu=GPU, job=JOB); ST_ref = {i: (r.detach().clone(), cv.detach().clone()) for i, (r, cv) in ST0.items()}; KV_ref = {li: (KV0[li][0].clone(), KV0[li][1].clone()) for li in FULL}
def st_changed(): return dict(lin=sum(int(not (torch.equal(ST0[i][0], ST_ref[i][0]) and torch.equal(ST0[i][1], ST_ref[i][1]))) for i in ST0), kv=sum(int(not (torch.equal(KV0[li][0], KV_ref[li][0]) and torch.equal(KV0[li][1], KV_ref[li][1]))) for li in FULL), n_lin=len(ST0))
v0 = VALL[-1]; ctx = lvb_ctx(v0); its = [it for it in LVBI if it['video'] == v0][:3]; mp = QMP + GWS * ctx['T']; E = ctx['secs']['own']; D['after_ctx'] = st_changed()
QS = [(it['x'], k) for it in its for k in range(4)]
with torch.no_grad():
    r0 = [read1('lvb', x, k, mp) for x, k in QS]; r0b = [read1('lvb', x, k, mp) for x, k in QS]; D['read1_repeat_identical'] = sum(int(a == b) for a, b in zip(r0, r0b)); D['after_read1'] = st_changed()
    y1 = [rnd(readY('lvb', [ids_of('lvb', x, k)], [mp])[0]) for x, k in QS]; D['after_single_row_readY'] = st_changed(); D['readY_single_vs_read1_identical'] = sum(int(a == b) for a, b in zip(y1, r0)); D['readY_single_vs_read1_maxdiff'] = max(max(abs(p - q) for p, q in zip(a, b)) for a, b in zip(y1, r0))
    r1 = [read1('lvb', x, k, mp) for x, k in QS]; D['read1_after_readY_identical_to_before'] = sum(int(a == b) for a, b in zip(r1, r0)); D['read1_after_readY_maxdiff'] = max(max(abs(p - q) for p, q in zip(a, b)) for a, b in zip(r1, r0))
    y2 = [rnd(readY('lvb', [ids_of('lvb', x, k)] * 2, [mp, mp])[0]) for x, k in QS]; D['readY_two_rows_vs_read1_identical'] = sum(int(a == b) for a, b in zip(y2, r0)); D['readY_two_rows_vs_read1_maxdiff'] = max(max(abs(p - q) for p, q in zip(a, b)) for a, b in zip(y2, r0))
    GP.data.zero_(); set_arm('G'); g0 = [gread('lvb', x, k, mp, E, 4) for x, k in QS]; D['after_gated'] = st_changed()
    D['gated0_vs_readY_single_identical'] = sum(int(a == b) for a, b in zip(g0, y1)); D['gated0_vs_readY_single_maxdiff'] = max(max(abs(p - q) for p, q in zip(a, b)) for a, b in zip(g0, y1)); D['gated0_vs_read1_identical'] = sum(int(a == b) for a, b in zip(g0, r0))
    # restore the stored state from the reference copy, then repeat with the batch-of-one state cloned
    for i in ST0: ST0[i][0].copy_(ST_ref[i][0]); ST0[i][1].copy_(ST_ref[i][1])
    _setB = setB
    def setB_clone(n, E=None):
        _setB(n, E)
        if n == 1: set_lin(TB, {i: (r.clone(), cv.clone()) for i, (r, cv) in ST0.items()})
    globals()['setB'] = setB_clone
    r2 = [read1('lvb', x, k, mp) for x, k in QS]; D['read1_after_restore_identical_to_first'] = sum(int(a == b) for a, b in zip(r2, r0))
    y3 = [rnd(readY('lvb', [ids_of('lvb', x, k)], [mp])[0]) for x, k in QS]; g3 = [gread('lvb', x, k, mp, E, 4) for x, k in QS]; r3 = [read1('lvb', x, k, mp) for x, k in QS]; D['clone_after'] = st_changed()
    D['clone_readY_single_vs_read1_identical'] = sum(int(a == b) for a, b in zip(y3, r0)); D['clone_gated0_vs_read1_identical'] = sum(int(a == b) for a, b in zip(g3, r0)); D['clone_gated0_vs_readY_identical'] = sum(int(a == b) for a, b in zip(g3, y3)); D['clone_read1_after_identical'] = sum(int(a == b) for a, b in zip(r3, r0))
    D['clone_gated0_vs_read1_maxdiff'] = max(max(abs(p - q) for p, q in zip(a, b)) for a, b in zip(g3, r0))
    # like-for-like cache check: fresh one-by-one writes from the SAME projector call as the cache
    soft = PROJW(torch.from_numpy(np.ascontiguousarray(ctx['W'], dtype=np.float32)).to(DEV)); mx = 0.0
    for t in (0, 7, 30):
        e = write1(soft[t], t, True); mx = max(mx, max(float((e[li][w][0].float() - ctx['KO'][li][w][t].float()).abs().max()) for li in FULL for w in (0, 1)))
    D['cache_vs_fresh_same_projector_call_maxabs'] = mx; D['n_reads'] = len(QS)
json.dump(D, open(f'{R19}/diag_alias.json', 'w'), indent=1); print('DIAG9', json.dumps(D), flush=True)
