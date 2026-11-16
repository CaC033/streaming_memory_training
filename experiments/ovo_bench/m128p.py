"""ovo-128 precompute (write side frozen): for each composed stream, ONE stream pass at the 8K budget with the 512-entry segment section carved
(m100lib.stream100 with m90lib.nsec_schedule, as m116t.stream_comp); at every 30-s segment end the own segment and the partner stream's segment
(by_prop pairing, same slot and positions) are written by a side forward from the current stream state with the LoRA on, cut out and the state
restored (= ovo-127's hook). Stored per stream (results/r128/pre/<split>/<target>.pt): the end cache (full-attention K/V + DeltaNet / conv
states), the question position mp, the layout, the own and other sections (group means; <= 51 groups x 10 entries), the multiple-choice
questions, and per question the reads at save time in the original option order: no section / constant gate 0.2 own / other.
Detail budget per stream (lead 2026-11-16): --bud matched = the budget in {2048, 4096, 8192} whose predicted kept share of the stream's tokens
(min(1, (2 x budget - carve) / stream tokens), carve estimated as 1000 + 20 x segments from ovo-116's validation rows) is closest to LVBench's
median kept share at 8K (0.228; ovo-127 video rows: (detail store + recent window) / stream tokens in the three store layers, range 0.149-0.323);
--bud 8192 = the fixed 8K budget (second validation column). The realised kept share is stored. Evidence and detail store are left untouched.
Checks on the first stream of every job: gate 0 + section == no section (bitwise, 3 questions); the reads from the reloaded file == the stored
ones (bitwise, 3 questions x 2 reads)."""
import os, sys, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--split', default='train'); ap.add_argument('--npairs', type=int, default=50); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--bud', default='matched'); ap.add_argument('--tag', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m128lib import *
from concurrent.futures import ThreadPoolExecutor
proj, WS = load_write_side(); OD = f'{R128}/pre/{args.split}{args.tag}'; os.makedirs(OD, exist_ok=True); LVB_SHARE = 0.228
if args.split == 'train': ALL, NPAIR = train_pairs(args.npairs)
else: ALL = val_streams()
todo = [(s, p) for i, (s, p) in enumerate(ALL) if i % args.nparts == args.part]
if args.smoke: todo = ALL[:args.smoke]
todo = [(s, p) for s, p in todo if not os.path.exists(f"{OD}/{s['target']}.pt")]
print('WRITE SIDE', json.dumps(WS), 'split', args.split, 'bud', args.bud, 'out', OD, 'streams', len(ALL), 'this job', len(todo), 'gpu', GPU, flush=True)
assert bool((MG.GATE['g'] == 0).all())
def prep(sp): s, p = sp; t0 = time.time(); pairs = decode_comp(s); t1 = time.time(); Bc = build_inp_pairs(pairs); return Bc, round(t1 - t0, 1), round(time.time() - t1, 1)
FIRST = [True]
@torch.no_grad()
def one(s, p, Bc, tdec, tprep):
    t0 = time.time(); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == s['nC'], (nC, s['nC']); P = S['P']; mp = maxpos(S, nC - 1)
    t1 = time.time(); VCc = vision_all(S); tv = time.time() - t1; kends = s['kends']; nT = len(kends); assert nT == s['nT']
    Wo = W_of(s); assert len(Wo) == nT, (len(Wo), nT); Wx = by_prop(W_of(p), nT); SOFT = {'own': proj(Wo), 'other': proj(Wx)}; RAW = {k: [None] * nT for k in SOFT}; SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    def hook(k, cache):
        if k not in SIDE_AT: return
        st_lin = lin_states(cache); N0 = {li: cache.layers[li].keys.shape[2] for li in FULL}; pp = (maxpos(S, k) + 1 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        for t in SIDE_AT[k]:
            for s_ in ('own', 'other'):
                with LZ.on(): lm(inputs_embeds=torch.cat([EV[:1], SOFT[s_][t], EV[1:]])[None], position_ids=pp, past_key_values=cache, use_cache=True)
                RAW[s_][t] = {li: (cache.layers[li].keys[:, :, N0[li]:].clone(), cache.layers[li].values[:, :, N0[li]:].clone()) for li in FULL}
                for li in FULL: cache.layers[li].keys = cache.layers[li].keys[:, :, :N0[li]]; cache.layers[li].values = cache.layers[li].values[:, :, :N0[li]]
                set_lin(cache, st_lin)
    tot = mp + 1 - P; carve = 1000 + 20 * nT; pred = {b: min(1.0, (2 * b - carve) / tot) for b in (2048, 4096, 8192)}
    bud = min(pred, key=lambda b: abs(pred[b] - LVB_SHARE)) if args.bud == 'matched' else int(args.bud)
    nsched = [min(bud, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    t1 = time.time(); cache, lay, st = stream100(S, seed_of(s['target']), VCc, nsched, nsec, hook=hook); ts = time.time() - t1; del VCc, S
    G = groups_for(nT); SEC = {k: sec_mean({li: torch.cat([RAW[k][t][li][0] for t in range(nT)]) for li in FULL}, {li: torch.cat([RAW[k][t][li][1] for t in range(nT)]) for li in FULL}, G) for k in RAW}; del RAW
    qs = mc_qs(s); base = {}; t1 = time.time(); CH = {}
    for q in qs:
        x = mcq(QF[q['id']]); b = dict(none=rnd(sc_of(cache, mp, x))); gate_set(0.2)
        try: b['c02_own'] = rnd(sc_of(cache, mp, x, SEC['own'])); b['c02_other'] = rnd(sc_of(cache, mp, x, SEC['other']))
        finally: gate_set(0.0)
        base[q['id']] = b
    tr = time.time() - t1
    if FIRST[0]: CH['gate0_section_equals_none'] = f"{sum(rnd(sc_of(cache, mp, mcq(QF[q['id']]), SEC['own'])) == base[q['id']]['none'] for q in qs[:3])}/{len(qs[:3])}"
    d = dict(target=s['target'], partner=p['target'], split=args.split, nC=nC, nT=nT, G=len(G), mp=mp, P=P, lay=[{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))],
             END=dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()}),
             SEC={k: {li: (SEC[k][0][li][0].cpu(), SEC[k][0][li][1].cpu()) for li in FULL} for k in SEC}, qs=qs, base=base, write=WS, gpu=GPU, job=JOB,
             bud=bud, tokens=tot, kept_share=round((lay[0]['old'] + lay[0]['rec']) / tot, 4), kept_share_pred={str(b): round(v, 4) for b, v in pred.items()},
             info=dict(sec_decode=tdec, sec_prep=tprep, sec_gpu_build=round(t1 - t0 - tv - ts - tr, 1), sec_vision=round(tv, 1), sec_stream=round(ts, 1), sec_reads=round(tr, 1), over_budget=st['over_base_max'], entries=[int(cache.layers[li].keys.shape[2]) for li in FULL]))
    path = f"{OD}/{s['target']}.pt"; t1 = time.time(); torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path); d['info']['sec_save'] = round(time.time() - t1, 1); del cache
    if FIRST[0]:
        d2, c2, S2 = load_pre(path); ok = tot = 0
        for q in qs[:3]:
            x = mcq(QF[q['id']]); ok += int(rnd(sc_of(c2, d2['mp'], x)) == base[q['id']]['none']); gate_set(0.2)
            try: ok += int(rnd(sc_of(c2, d2['mp'], x, S2['own'])) == base[q['id']]['c02_own'])
            finally: gate_set(0.0)
            tot += 2
        CH['reloaded_reads_equal_stored'] = f'{ok}/{tot}'; CH['pass'] = bool(ok == tot and CH['gate0_section_equals_none'] == f'{len(qs[:3])}/{len(qs[:3])}'); print('CHECK', json.dumps(CH), flush=True); FIRST[0] = False; del c2, S2, d2
    acc = lambda k: sum(int(np.argmax(base[q['id']][k])) == QF[q['id']]['gt'] for q in qs)
    print('STREAM', json.dumps(dict(target=s['target'], nC=nC, nT=nT, bud=bud, tokens=d['tokens'], kept_share=d['kept_share'], pred=d['kept_share_pred'], old=lay[0]['old'], rec=lay[0]['rec'], q=len(qs), right=dict(none=acc('none'), c02_own=acc('c02_own'), c02_other=acc('c02_other')), mb=round(os.path.getsize(path) / 1e6), total=round(time.time() - t0, 1), **d['info'])), flush=True)
    torch.cuda.empty_cache()
EX = ThreadPoolExecutor(1); fut = EX.submit(prep, todo[0]) if todo else None
for i, (s, p) in enumerate(todo):
    Bc, tdec, tprep = fut.result(); fut = EX.submit(prep, todo[i + 1]) if i + 1 < len(todo) else None
    one(s, p, Bc, tdec, tprep); del Bc
print('ALL_DONE128P', flush=True); sys.stdout.flush(); os._exit(0)
