"""ovo-128 addendum (lead 2026-11-16): read-only check on the precomputed streams (m128p.py; frozen write side, stream-state writes). No training.
Question: is the segment content lost at write time in the stream, or only at read time with ~50 segments present / through the gated read?
Reads per question (training prompt, m106lib.qa_read letter scores; cyclic option orders), detail store masked unless stated:
  m_none                     prefix + recent window, no section
  m_sh:own / other           + all segments, one shared softmax (empty bias dict)
  m_g<c>:own / other         + all segments, separate softmax x constant gate c, c in 0.2 / 0.5 / 1 / 2
  m_ev:own / other           prefix + recent window + ONLY the evidence segments' entries (q['ev_segs']), shared softmax
  p_none, p_ev:own / other   prefix K/V only (no detail store, no recent window; DeltaNet states of the stream end) + only the evidence segments
  f_none, f_ev:own / other   a fresh prompt-prefix cache (no stream at all, as the ovo-118 layout) + only the evidence segments; the question keeps
                             the stream-end position, so its distance to the entries is the same as in the stream
'own' = the entries written from this stream's segments, 'other' = the entries written at the same slots / same stream state from the partner
stream's segments. Evidence segments = q['ev_segs'] (stream segment indices; sections here are unmerged, one group per segment).
Run as narrowed by the lead (2026-11-16, 'content not written' is already ruled out by LVBench): --set narrow on the validation streams
(m_none, m_g0.2, m_g1.0, f_none), --set none_only on the training streams (m_none, f_none); the other reads above were not run."""
import os, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--dirs', default='matched=results/r128/pre/val,k8=results/r128/pre/val8k'); ap.add_argument('--orders', type=int, default=4); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
ap.add_argument('--outdir', default='results/r128/diag'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--set', default='narrow')   # narrow (lead 2026-11-16): m_none, m_g0.2, m_g1.0, f_none; none_only: m_none, f_none; full: everything listed above
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m128lib import *
import glob
GC = (0.2, 0.5, 1.0, 2.0) if args.set == 'full' else (0.2, 1.0) if args.set == 'narrow' else (); FULLSET = args.set == 'full'; assert bool((MG.GATE['g'] == 0).all())
def with_gate(g, fn):
    gate_set(g)
    try: return fn()
    finally: gate_set(0.0)
FIRST = [True]
for kv in args.dirs.split(','):
    tag, dir_ = kv.split('='); OD = f'{B}/{args.outdir}/{tag}'; os.makedirs(OD, exist_ok=True)
    files = sorted(glob.glob(f'{B}/{dir_}/*.pt')); files = [f for i, f in enumerate(files) if i % args.nparts == args.part][:args.smoke or None]
    for f in files:
        t = os.path.basename(f)[:-3]
        if os.path.exists(f'{OD}/{t}.jsonl'): continue
        t0 = time.time(); d, cache, SEC = load_pre(f); mp = d['mp']; qs = d['qs']; LG = {q['id']: {} for q in qs}; assert d['G'] == d['nT'], 'section merged'
        with torch.no_grad():
            R = lambda c_, x, SE=None: rnd(sc_of(c_, mp, x, SE)); full = kv_of(cache); mk = masked_kv(cache, d['lay']); pk = {li: (full[li][0][:, :, :d['lay'][j]['P']], full[li][1][:, :, :d['lay'][j]['P']]) for j, li in enumerate(FULL)}; fresh = tmpl_cache()
            def ev_of(q, k):
                idx = torch.tensor([GWS * s_ + i for s_ in q['ev_segs'] for i in range(GWS)], device=DEV); assert max(q['ev_segs']) < d['nT']
                return ({li: (SEC[k][0][li][0][:, :, idx], SEC[k][0][li][1][:, :, idx]) for li in FULL}, {})
            for q in qs:
                n = min(args.orders, len(QF[q['id']]['options'])) if args.orders < 4 else len(QF[q['id']]['options']); L_ = LG[q['id']]
                for k in range(n):
                    x = mcq(QF[q['id']], k); EVS = {s_: ev_of(q, s_) for s_ in ('own', 'other')}
                    set_kv(cache, mk); L_[f'm_none@o{k}'] = R(cache, x)
                    for s_ in ('own', 'other'):
                        if FULLSET: L_[f'm_sh:{s_}@o{k}'] = R(cache, x, (SEC[s_][0], {})); L_[f'm_ev:{s_}@o{k}'] = R(cache, x, EVS[s_])
                        for c_ in GC: L_[f'm_g{c_}:{s_}@o{k}'] = with_gate(c_, lambda: R(cache, x, SEC[s_]))
                    if FULLSET:
                        set_kv(cache, pk); L_[f'p_none@o{k}'] = R(cache, x)
                        for s_ in ('own', 'other'): L_[f'p_ev:{s_}@o{k}'] = R(cache, x, EVS[s_])
                    set_kv(cache, full); L_[f'f_none@o{k}'] = R(fresh, x)
                    if FULLSET:
                        for s_ in ('own', 'other'): L_[f'f_ev:{s_}@o{k}'] = R(fresh, x, EVS[s_])
            SM = {}
            if FIRST[0]:
                q = qs[0]; x = mcq(QF[q['id']]); set_kv(cache, mk); a = with_gate(0.0, lambda: R(cache, x, SEC['own'])); set_kv(cache, full)
                SM = dict(masked_gate0_equals_masked_none=bool(a == LG[q['id']]['m_none@o0']), full_none_equals_stored=bool(R(cache, x) == d['base'][q['id']]['none'])); SM['pass'] = all(SM.values()); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
        rows = [dict(kind='q', id=q['id'], target=t, stem=q.get('stem', t), is_target=q.get('is_target', 1), gt=QF[q['id']]['gt'], n=len(QF[q['id']]['options']), dist=q['dist'], ev_segs=q['ev_segs'], whole=q.get('whole'), lg=LG[q['id']]) for q in qs]
        vrow = dict(kind='stream', target=t, tag=tag, set=args.set, bud=d.get('bud'), kept_share=d.get('kept_share'), nC=d['nC'], nT=d['nT'], orders=args.orders, smoke=SM, gpu=GPU, job=JOB, total=round(time.time() - t0, 1))
        with open(f'{OD}/{t}.jsonl.tmp', 'w') as fo:
            for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
        os.replace(f'{OD}/{t}.jsonl.tmp', f'{OD}/{t}.jsonl'); print('DIAG', tag, t, 'q', len(qs), 'sec', vrow['total'], flush=True); del cache, SEC, fresh; torch.cuda.empty_cache()
print('ALL_DONE128D', flush=True); sys.stdout.flush(); os._exit(0)
