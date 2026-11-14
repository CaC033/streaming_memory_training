"""ovo-119 diagnostic 2: the smoke found gated(g = 0) != question-only (2/12 identical) while a clean process gives 12/12. Repeat the test
after each operation the smoke ran before it, to find which one changes the result. Uses m119.py as a library (--mode lib)."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.argv = ['m119.py', '--mode', 'lib']; __file__ = f'{HERE}/m119.py'
exec(compile(open(f'{HERE}/m119.py').read(), f'{HERE}/m119.py', 'exec'), globals())
D = dict(gpu=GPU, job=JOB, gate_absmax_at_start=float(GP.abs().max()), qlora=R9['qlora']); v0 = VALL[-1]; ctx = lvb_ctx(v0); its = [it for it in LVBI if it['video'] == v0][:6]; mp = QMP + GWS * ctx['T']; E = ctx['secs']['own']; QS = [(it['x'], k) for it in its[:3] for k in range(4)]
@torch.no_grad()
def test(name):
    a = [gread('lvb', x, k, mp, E, 4) for x, k in QS]; b = [read1('lvb', x, k, mp) for x, k in QS]; y = [rnd(readY('lvb', [ids_of('lvb', x, k)], [mp])[0]) for x, k in QS]
    D[name] = dict(gated0_vs_read1_identical=sum(int(p == q) for p, q in zip(a, b)), gated0_vs_read1_maxdiff=max(max(abs(s - t) for s, t in zip(p, q)) for p, q in zip(a, b)), readY_vs_read1_identical=sum(int(p == q) for p, q in zip(y, b)),
                   gated0_vs_readY_identical=sum(int(p == q) for p, q in zip(a, y)), read1_vs_first_identical=sum(int(p == q) for p, q in zip(b, D.get('_b0', b))), gate_absmax=float(GP.abs().max()), nan=sum(int(any(s != s for s in p)) for p in a))
    D.setdefault('_b0', b); print('T', name, json.dumps(D[name]), flush=True)
test('0_clean')
with torch.no_grad():
    for it in its: eval_one(it, ctx, 'N0', probe=False)
test('1_after_N0_eval_no_probe')
with torch.no_grad():
    for it in its: eval_one(it, ctx, 'N0', probe=True)
test('2_after_N0_eval_with_probe')
fr = kv_single(ctx['W'][[0, 7, 30]], [0, 7, 30]); test('3_after_fresh_single_writes')
kb = kv_batched(ctx['W'], range(ctx['T'])); test('4_after_batched_writes')
with torch.no_grad(): readY('lvb', [ids_of('lvb', its[0]['x'], 0)] * 3, [mp] * 3)
test('5_after_three_row_read')
D.pop('_b0'); json.dump(D, open(f'{R19}/diag_trigger.json', 'w'), indent=1); print('DIAG9B', json.dumps(D), flush=True)
