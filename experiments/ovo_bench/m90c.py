"""ovo-90 caching (frozen Qwen3.5-9B). Per long_train stream of results/r90/data.json:
teacher = full KV (all tokens, block prefill 48 chunks); for each of the 20 questions: 5 letter scores and the block outputs of the 8
full-attention layers (hidden_states[li+1]) at every answer-suffix token (fp16). Student snapshot = B1 stream with the segment budget
carved out for cap 512 / m=16 (nsec = 16*min(#segments so far, 32): the largest m, so every m <= 16 stays within the base budget):
8-layer KV, DeltaNet/conv state, layout, max position; plus each segment's stream position (max position after its end chunk + 1).
Smoke: rotation numerics of isolated segment KV, base-counter identity, per-chunk budget, gradient of the per-layer segment bias."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--streams', default=''); ap.add_argument('--outdir', default='results/r90/cache')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m90lib import *
DATA = json.load(open(f'{B}/results/r90/data.json')); OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True)
CAPSEG, MCARVE = 512, 16
if args.streams: todo = [o for o in DATA if str(o['stream']) in args.streams.split(':')]
elif args.smoke: todo = [min(DATA, key=lambda o: o['nC'])]
else: todo = DATA[args.part::args.nparts]
todo = [o for o in todo if not os.path.exists(f"{OD}/{o['stream']}.json")]
@torch.no_grad()
def teacher(S, VCc, o, mp):
    cache = full_encode(S, VCc); out = []
    for q in o['questions']:
        sid = sid5(q); lg, H = qpass(cache, mp, sid)
        out.append(dict(sid=sid.cpu(), H=H.half().cpu(), lg=lg.cpu(), gt=q['gt']))
    del cache; torch.cuda.empty_cache(); return out
def one(o, pairs):
    t0 = time.time(); tim = {}; Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == o['nC']; P = S['P']
    mp = maxpos(S, nC - 1); t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    kends = [w['kend'] for w in o['wins']]; tpos = [maxpos(S, ke) + 1 for ke in kends]
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; seed = int(o['stream'])
    t1 = time.time(); T = teacher(S, VCc, o, mp); tim['teacher'] = round(time.time() - t1, 1)
    tacc = sum(int(np.argmax(x['lg'].numpy())) == x['gt'] for x in T)
    nsec = nsec_schedule(kends, nC, MCARVE, CAPSEG); SM = {}
    if args.smoke:
        trb = []; t1 = time.time(); cb, layb, stb = stream90(S, seed, VCc, nsched, [0] * nC, track=trb); tim['base_stream'] = round(time.time() - t1, 1)
        SM['base_counter_equals_detail_counts'] = all(all(c == v for c in cs) for v, cs, _, _ in trb); SM['base_total_equals_counter_total'] = all(a == b for _, _, a, b in trb)
        Kb = {li: cb.layers[li].keys.shape[2] for li in FULL}; del cb; torch.cuda.empty_cache()
    trc = []; t1 = time.time(); cache, lay, st = stream90(S, seed, VCc, nsched, nsec, track=trc); tim['stream'] = round(time.time() - t1, 1)
    budget = dict(max_over=max(a - b for _, _, a, b in trc), min_over=min(a - b for _, _, a, b in trc), seg_end=NL8 * nsec[-1], base_end=trc[-1][3])
    if args.smoke:
        SM['carved_le_base_every_chunk'] = budget['max_over'] <= 0; SM['budget'] = budget
        # isolated + rotated segment KV vs the same isolated context with all positions shifted (exactness of the uniform rotation)
        pj = load_proj(f'{B}/results/r85/ckpt/abl_distill.pt', 8); pj.eval(); z = {}
        W = []
        for w in o['wins'][:4]:
            f = w['file']; z.setdefault(f, np.load(f'{B}/results/r85/wemm/{f}')); W.append(z[f]['wvec'][w['row']].astype(np.float32))
        with torch.no_grad():
            soft = pj(torch.from_numpy(np.stack(W)).to(DEV)); pre = S['ids'][:P]; tp = torch.tensor(tpos[:4], device=DEV)
            A = iso_kv(soft, pre, tp); Bk = iso_kv(soft, pre, tp, shift=tp - P); A0 = iso_kv(soft, pre, tp, shift=torch.zeros_like(tp))
            rk = {li: float((A[li][0].float() - Bk[li][0].float()).norm() / Bk[li][0].float().norm()) for li in FULL}
            rv = {li: float((A[li][1].float() - Bk[li][1].float()).norm() / Bk[li][1].float().norm()) for li in FULL}
            r0 = {li: float((A0[li][1].float() - Bk[li][1].float()).norm() / Bk[li][1].float().norm()) for li in FULL}
            mk = max(float((A[li][0].float() - Bk[li][0].float()).abs().max()) for li in FULL)
        SM['rot_K_rel_err_per_layer'] = {k: round(v, 5) for k, v in rk.items()}; SM['rot_V_rel_diff_per_layer'] = {k: round(v, 5) for k, v in rv.items()}
        SM['V_rel_diff_shift0_vs_shifted'] = {k: round(v, 5) for k, v in r0.items()}; SM['rot_K_max_abs'] = round(mk, 4); SM['tpos_first4'] = tpos[:4]; SM['P'] = P
        # gradient of the per-layer segment bias: autograd vs central finite difference (layer 3)
        bvec = torch.zeros(NL8, device=DEV, requires_grad=True); groups = [[t] for t in range(4)]
        q = o['questions'][0]; sid = sid5(q)
        with torch.no_grad(): kv = iso_kv(soft, pre, tp)
        E, BZ = section(kv, groups, bvec); lg, H = qpass(cache, mp, sid, E, BZ); f = lg.log_softmax(-1)[q['gt']]; f.backward()
        def fval(e):
            with torch.no_grad():
                bb = torch.zeros(NL8, device=DEV); bb[0] = e; E2, BZ2 = section(kv, groups, bb); l2, _ = qpass(cache, mp, sid, E2, BZ2, lens=False); return float(l2.log_softmax(-1)[q['gt']])
        fd = (fval(0.5) - fval(-0.5)) / 1.0
        g_ = bvec.grad; SM['bias_grad_autograd_layer3'] = None if g_ is None else round(float(g_[0]), 5); SM['bias_grad_fd_layer3'] = round(fd, 5); SM['bias_grad_all'] = None if g_ is None else [round(float(x), 5) for x in g_]
        with torch.no_grad():
            l_ns, _ = qpass(cache, mp, sid, lens=False); SM['student_noseg_vs_teacher_letters'] = [[round(float(x), 3) for x in l_ns], [round(float(x), 3) for x in T[0]['lg']]]
    snap = dict(K={li: cache.layers[li].keys.cpu() for li in FULL}, V={li: cache.layers[li].values.cpu() for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()},
                P=P, mp=mp, pre=S['ids'][:P].cpu(), lay=lay, tpos=tpos, nsec_end=nsec[-1], mpk=[maxpos(S, k) for k in range(nC)])
    torch.save(snap, f"{OD}/{o['stream']}_snap.pt"); torch.save(T, f"{OD}/{o['stream']}_teach.pt")
    info = dict(stream=o['stream'], split=o['split'], nC=nC, P=P, mp=mp, nwins=len(kends), sec=tim, total=round(time.time() - t0, 1), teacher_right=tacc, nq=len(T),
                budget=budget, stream_stats=st, lay=lay, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=torch.cuda.get_device_name(0))
    json.dump(info, open(f"{OD}/{o['stream']}.json", 'w')); print(json.dumps(info), flush=True)
    del S, VCc, cache, snap, T; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'streams', [o['stream'] for o in todo], flush=True)
from concurrent.futures import ThreadPoolExecutor
EX = ThreadPoolExecutor(1); fut = {0: EX.submit(decode_stream, todo[0])} if todo else {}
for j, o in enumerate(todo):
    t1 = time.time(); pairs = fut.pop(j).result(); print(o['stream'], 'decode wait', round(time.time() - t1, 1), flush=True)
    if j + 1 < len(todo): fut[j + 1] = EX.submit(decode_stream, todo[j + 1])
    one(o, pairs); del pairs
print('ALL_DONE', flush=True)
