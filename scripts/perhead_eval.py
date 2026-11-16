"""LVBench streaming evaluation: detail store A (S1) vs per-(layer, KV head) retention modes (streammem.stores.FAC), same video stream.
Port of experiments/ovo_bench/m70.py (ovo-70) onto the streammem package; same outputs bit for bit (checked by scripts/smoke/equiv.slurm).

One output file per video: <outdir>/v/<video_rel>.jsonl with one 'q' row per question and a final 'video' row.
  q row: R[reading] = {lg: option scores, sh: {layer: [evidence, old, recent] attention share per query head}}, cov[reading] = evidence coverage.
Resumable: videos whose file exists are skipped.
Example (one short video, 2 questions):
  python scripts/perhead_eval.py --outdir runs/smoke_perhead --smoke 2 --modes B0,B1
"""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', required=True); ap.add_argument('--smoke', type=int, default=0, help='N>0: shortest video, first N questions')
ap.add_argument('--videos', default='', help='comma-separated video_rel list; use --videos=<list> when an id starts with "-"')
ap.add_argument('--M', type=int, default=8192, help='entries per full-attention layer incl. prefix and recent window')
ap.add_argument('--recent', type=int, default=1024); ap.add_argument('--nq', type=int, default=128)
ap.add_argument('--qfile', default=None); ap.add_argument('--seed_index', default=None)
ap.add_argument('--modes', default='B0,B1,B2', help='keys of streammem.stores.FAC; B1 = current best')
ap.add_argument('--check_stop', type=int, default=0, help='smoke: B3 vs B0 must agree bit for bit while the budget is not yet full')
ap.add_argument('--audit-retention-every', type=int, default=0, help='Audit every Nth B1 eviction in the first full-attention layer, KV head 0')
ap.add_argument('--audit-cosine', type=float, default=0.9)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
if args.audit_retention_every < 0 or not -1.0 <= args.audit_cosine <= 1.0:
    ap.error('audit cadence must be nonnegative and cosine threshold must be in [-1, 1]')
if args.audit_retention_every and 'B1' not in args.modes.split(','):
    ap.error('retention audit requires B1 in --modes')
if args.audit_retention_every and args.smoke and 'smoke' not in args.outdir:
    ap.error('retention smoke output path must contain smoke')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, numpy as np, torch.nn.functional as Fn
from streammem import paths
from streammem.backbone import FULL, VTOK, DEV, build_gpu, maxpos
from streammem.video import load_questions, nvis, Vid, build_inp, qprefix, evchunks
from streammem.passes import kid_of, suffix
from streammem.stores import stream_A, stream_layers, FAC
from streammem.retention_audit import RetentionAudit
from streammem import reading
reading.install()
QALL = load_questions(args.qfile or paths.LVB_QFILE)
OD = os.path.abspath(args.outdir); os.makedirs(f'{OD}/v', exist_ok=True)
VALL = sorted({x['video_rel'] for x in QALL.values()}); SIDX = json.load(open(args.seed_index or paths.SEED_INDEX))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load)); assign[j].append(v); load[j] += need[v]
if args.videos: vids = args.videos.split(',')
elif args.smoke: vids = [sorted(VALL, key=lambda v: need[v])[0]]
else: vids = assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
MODES = [m for m in args.modes.split(',') if m]
def R4(t): return [round(float(u), 4) for u in t]
def cpu_full(v):
    V = Vid(v, QALL, all_frames=True); assert V.nC == need[v], (V.nC, need[v]); Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc
def gpuS(Bc):
    S = build_gpu(Bc); S['ks'] = Bc['ks']; return S
pre_q, post_q = qprefix()
def one_video(v, Bc):
    t0 = time.time(); S = gpuS(Bc); nC = len(S['spans']); P = S['P']
    seed = 0 * 100003 + int(SIDX[v]); qs = qof(v)
    if args.smoke: qs = qs[:args.smoke]
    RES = {i: {} for i in qs}; VST = {}; tim = {}; CST = {}; NKV = None
    audits = {}
    def prep(ncs):
        nck = nC if ncs is None else ncs; mp = maxpos(S, nck - 1); N = S['spans'][nck - 1][1]; Q = {}
        for i in qs:
            x = QALL[i]; evk = [k for k in evchunks(x, nC) if k < nck] if x.get('ev_a') is not None else []
            evpos = torch.cat([torch.arange(*S['spans'][k], device=DEV) for k in evk]) if evk else torch.zeros(0, dtype=torch.long, device=DEV)
            Q[i] = dict(sid=suffix(x, post_q), evk=evk, evpos=evpos)
        return mp, N, Q
    def answer(name, cache, toks, rs, mp, N, Q, out):
        """toks: per layer (NKV, N_j) token ids of the cache entries."""
        lb0 = torch.zeros(N, dtype=torch.int8, device=DEV); lb0[P:rs] = 1; lb0[rs:] = 2
        for i in qs:
            lb = lb0.clone(); lb[Q[i]['evpos']] += 4
            lg, sh, vec = reading.read(cache, mp, Q[i]['sid'], lab={li: lb[toks[j]] for j, li in enumerate(FULL)})
            out[i][name] = dict(lg=R4(lg), sh=sh)
        torch.cuda.empty_cache()
    def cov_stats(name, toks, rs, Q, out, NKV):
        Nold = rs - P; B = torch.zeros(len(FULL), NKV, Nold, dtype=torch.bool, device=DEV)
        for j, t in enumerate(toks):
            o = t[(t >= P) & (t < rs)].view(NKV, -1)
            if o.numel(): B[j].scatter_(1, o - P, True)
        anyc = B.any(0).any(0); anye = B[:4].any(0).any(0)
        VST[name] = dict(cover_any=round(float(anyc.float().mean()), 5), cover_early=round(float(anye.float().mean()), 5), n_old_per_layer=[int(B[j].sum(1).max()) for j in range(len(FULL))])
        for i in qs:
            ep = Q[i]['evpos']; eo = ep[ep < rs]
            out[i].setdefault('cov', {})[name] = None if len(eo) == 0 else dict(n_ev_old=len(eo), ev_tok_any=round(float(anyc[eo - P].float().mean()), 4),
                ev_tok_early=round(float(anye[eo - P].float().mean()), 4), ev_frac_per_cell=round(float(B[:, :, eo - P].float().mean()), 4))
        del B
    def run_all(ncs, modes, out):
        mp, N, Q = prep(ncs)
        t1 = time.time(); cA, meta, VCc, n1, nr1 = stream_A(S, seed, M=args.M, recent=args.recent, nq=args.nq, ncs=ncs)
        tim['S1_stream' if ncs is None else 'chk_S1'] = round(time.time() - t1, 1); NKV = cA.layers[FULL[0]].keys.shape[1]
        tokA = meta['tok']; kind = meta['kind']; rec = tokA[kind == 2]; rs = int(rec.min()); assert bool((rec == torch.arange(rs, N, device=DEV)).all())
        tA = [tokA[None].expand(NKV, -1)] * len(FULL)
        answer('S1', cA, tA, rs, mp, N, Q, out)
        if ncs is None: cov_stats('S1', tA, rs, Q, out, NKV)
        nA = len(tokA); del cA; torch.cuda.empty_cache()
        for m in modes:
            observer = None
            fac = [2] * (len(FULL) // 2) + [0] * (len(FULL) // 2) if m == 'B1' else m
            if args.audit_retention_every and m == 'B1' and ncs is None:
                observer = RetentionAudit(
                    S['spans'], S['ids'], VTOK, FULL[0], args.audit_retention_every, args.audit_cosine, seed,
                )
            t1 = time.time()
            cc, toks, st = stream_layers(
                S, fac, seed, VCc, n1, nr1, recent=args.recent, nq=args.nq, ncs=ncs, on_evict=observer,
            )
            tim[f'{m}_stream' if ncs is None else f'chk_{m}'] = round(time.time() - t1, 1)
            if observer is not None:
                audits[m] = dict(layer=FULL[0], kv_head=0, threshold=args.audit_cosine,
                                 evictions=observer.evictions, cadence=observer.every, samples=observer.rows)
            answer(m, cc, toks, rs, mp, N, Q, out)
            if ncs is None: cov_stats(m, toks, rs, Q, out, NKV); CST[m] = dict(st, nA=nA)
            del cc, toks; torch.cuda.empty_cache()
            print('  ', v, m, tim, st, flush=True)
        return Q, rs, VCc
    if args.check_stop:
        CHK = {i: {} for i in qs}; run_all(args.check_stop, ['B0', 'B3'], CHK)
        for i in qs: print('SMOKE check_stop', args.check_stop, 'q', i, 'B3 vs B0 max|dlg|', max(abs(x - y) for x, y in zip(CHK[i]['B3']['lg'], CHK[i]['B0']['lg'])), flush=True)
    Q, rs, VCc = run_all(None, MODES, RES)
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], gt=QALL[i]['gt'], nC=nC, evk=[Q[i]['evk'][0], Q[i]['evk'][-1]] if Q[i]['evk'] else None,
                 cov=RES[i].pop('cov'), R=RES[i]) for i in qs]
    vrow = dict(kind='video', video=v, nC=nC, P=P, rs=rs, stats=VST, cell_stream=CST, sec=tim, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), sec_total=round(time.time() - t0, 1), smoke=args.smoke)
    if audits:
        vrow['retention_audit'] = audits
    f = f'{OD}/v/{v}.jsonl'
    with open(f + '.tmp', 'w') as fo:
        for r_ in rows: fo.write(json.dumps(r_) + '\n')
        fo.write(json.dumps(vrow) + '\n')
    os.replace(f + '.tmp', f)
    print(v, 'chunks', nC, 'times', tim, flush=True)
    del S, VCc; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
print('part', args.part, 'videos', vids, flush=True)
from concurrent.futures import ThreadPoolExecutor
todo = [v for v in vids if not os.path.exists(f'{OD}/v/{v}.jsonl')]
EX = ThreadPoolExecutor(1); fut = {todo[0]: EX.submit(cpu_full, todo[0])} if todo else {}
for j, v in enumerate(todo):
    Bc = fut.pop(v).result()
    if j + 1 < len(todo): fut[todo[j + 1]] = EX.submit(cpu_full, todo[j + 1])
    one_video(v, Bc); del Bc
print('ALL_DONE', flush=True)
