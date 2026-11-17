"""ovo-139 (2026-11-17, no training): read-time attention filtering of the detail store (REFOCUS-style, variant E = per entry).
System = 'detail store alone' (r0): frozen Qwen3.5-2B, B1-like store (layers 3/7/11 hold the per-KV-head detail store; 15/19/23 prefix + recent window),
segment section carved and not read, questions at stream end. Storage unchanged; the filter is computed per question at read time.
Filter (layers with a detail store only): for EVERY suffix query position i and query head h, p = softmax(q K^T * scaling + causal) in fp32 over
all n_visible(i) = nc + i + 1 keys; store entries j in [P, P + old) with p[h, i, j] < alpha / n_visible(i) get -inf; prefix, recent window and
suffix keys are never masked; the masked logits go through the same SDPA call as m90lib.attn90 (= renormalisation over the remaining keys).
Lead decision 2026-11-17 (plan B): caches hold no entry -> time / visual flag, so the filter acts on ALL store entries (about 13% non-visual,
ovo-137 count); no variant W; no re-stream.
--mode lvb : results/r130|r136/lvb_cache (m130b format), prompt / scoring as m136 (qpass + lscore, cached sid, 4 cyclic orders), imports as m137.
--mode val : results/r128/pre/val8k (m128p), prompt / scoring as m128e val (qa_read + mcq, n cyclic orders), only the dedup row per question id
             (m128lib.dedup over results/r128/eval/val_k8 rows) -> 209 questions.
Reads per question x order: r0 (filter off), E<alpha> for alpha in --alphas. Checks: r0 vs stored ref (bitwise), alpha = 0 through the filter
path == r0 (bitwise, first video / stream), masks outside the store slice (must be 0), probability sums.
Output results/r139/<mode>/<video>.jsonl (resume: done files skipped)."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--mode', default='lvb'); ap.add_argument('--videos', default=''); ap.add_argument('--part', type=int, default=0)
ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--alphas', default='0.25,0.5,1.0'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--outdir', default='results/r139')
args = ap.parse_args(); MODE = args.mode; sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if MODE == 'lvb':
    from m104lib import *
    import m110lora as LZ
    LZ.install(lm, FULL)
    import m111g as MG
else:
    from m128lib import *
import m90lib as _m9
ALPHAS = [float(a) for a in args.alphas.split(',')]; TAG = lambda a: f'E{a:g}'
OD = f'{B}/{args.outdir}/{MODE}' + ('_smoke' if args.smoke else ''); os.makedirs(OD, exist_ok=True)
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
assert bool((MG.GATE['g'] == 0).all())
# ---- outermost attention wrapper
IMPL = model.config._attn_implementation; _inner = _m9.ALL_ATTENTION_FUNCTIONS[IMPL]
FILT = {'alpha': None, 'rng': {}, 'st': {}, 'chk': [0, 0.0]}
def attn139(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if FILT['alpha'] is None or not _m9.TRN['on'] or li not in FILT['rng']: return _inner(module, query, key, value, attention_mask, **kw)
    assert _m9.TRN['bias'].get(li) is None
    with torch.no_grad():
        P_, no = FILT['rng'][li]; nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; dev = query.device; assert P_ + no <= nc
        i = torch.arange(nq, device=dev)[:, None]; j = torch.arange(nk, device=dev)[None, :]
        m = torch.zeros(nq, nk, dtype=torch.float32, device=dev).masked_fill(j > nc + i, float('-inf'))
        sc_ = kw.get('scaling', getattr(module, 'scaling', None)); Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
        s = torch.matmul(query[0].view(Hk, rep, nq, d).float(), key[0][:, None].float().transpose(-1, -2)) * sc_ + m
        p = torch.softmax(s, -1).reshape(Hq, nq, nk); del s
        nvis = (nc + torch.arange(nq, device=dev) + 1).float(); thr = FILT['alpha'] / nvis
        ps = p[:, :, P_:P_ + no]; drop = ps < thr[None, :, None]
        mh = m[None].repeat(Hq, 1, 1); mh[:, :, P_:P_ + no] = mh[:, :, P_:P_ + no].masked_fill(drop, float('-inf'))
        out_ = torch.isinf(mh) != torch.isinf(m)[None]; out_[:, :, P_:P_ + no] = False
        FILT['chk'][0] += int(out_.sum()); FILT['chk'][1] = max(FILT['chk'][1], float((p.sum(-1) - 1).abs().max()))
        pre = ps.sum(-1); dm = (ps * drop).sum(-1); post = (pre - dm) / (1 - dm).clamp_min(1e-12)
        FILT['st'][li] = (float(drop.float().mean()), float(pre.mean()), float(post.mean()))
    _m9.TRN['calls'] += 1
    return _m9.m78lib._sdpa(module, query, key, value, mh.to(query.dtype)[None], dropout=0.0, scaling=sc_, is_causal=False)
_m9.ALL_ATTENTION_FUNCTIONS[IMPL] = attn139
def set_rng(lay): FILT['rng'] = {FULL[j]: (lay[j]['P'], lay[j]['old']) for j in range(len(FULL)) if lay[j]['old'] > 0}
def with_alpha(a, fn):
    FILT['alpha'] = a; FILT['st'] = {}
    try: out = fn(); st = [list(FILT['st'][li]) for li in sorted(FILT['rng'])]
    finally: FILT['alpha'] = None
    return out, st
r4 = lambda t: [round(float(x), 4) for x in t]
if MODE == 'lvb':
    VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; C130, C136 = f'{B}/results/r130/lvb_cache', f'{B}/results/r136/lvb_cache'
    def cpath(v): return f'{C130}/{v}.pt' if os.path.exists(f'{C130}/{v}.pt') else f'{C136}/{v}.pt'
    def cache_from(state):   # m130b.cache_from verbatim (as m136)
        with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
        set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm
    vids = [v for v in args.videos.split(',') if v] or VALL; assert all(v in VALL for v in vids); UNITS = vids
else:
    VL = [s['target'] for s, p in val_streams()]; UNITS = [t for i, t in enumerate(VL) if i % args.nparts == args.part]
    rows8 = [x for t in VL for x in map(json.loads, open(f'{B}/results/r128/eval/val_k8/{t}.jsonl')) if x.get('kind') == 'q']
    PICK = {(r['target'], r['id']) for r in dedup(rows8)}; REF8 = {(r['target'], r['id']): r['lg'] for r in rows8}; assert len({i for _, i in PICK}) == len(PICK)
if args.smoke: UNITS = UNITS[:1]
FIRST = [True]
@torch.no_grad()
def one(u):
    t0 = time.time()
    if MODE == 'lvb':
        d = torch.load(cpath(u), map_location='cpu', weights_only=False); assert d['video'] == u; cache = cache_from(d['END']); mp = d['mp']
        items = [(i, QALL[i]['gt'], 4, QALL[i]['task']) for i in d['qs']]
        def read(i, k): return qpass(cache, mp, d['sid'][f'{i}@o{k}'].to(DEV), None, None, lens=False, scorer=lscore)[0]
        def ref(i, k): return d['ref'][i][f'r0@o{k}']
    else:
        d = torch.load(f'{B}/results/r128/pre/val8k/{u}.pt', map_location='cpu', weights_only=False); cache = cache_from(d['END']); mp = d['mp']
        items = [(q['id'], QF[q['id']]['gt'], len(QF[q['id']]['options']), q.get('stem', u)) for q in d['qs'] if (u, q['id']) in PICK]
        def read(i, k): return sc_of(cache, mp, mcq(QF[i], k))
        def ref(i, k): return REF8[(u, i)][f'r0@o{k}']
    if args.smoke: items = items[:args.smoke]
    set_rng(d['lay']); assert len(FILT['rng']) == 3, FILT['rng']
    for li in FULL: assert cache.layers[li].keys.shape[2] == d['lay'][FULL.index(li)]['P'] + d['lay'][FULL.index(li)]['old'] + d['lay'][FULL.index(li)]['rec']
    SM = {}; LG = {}; ST = {}; nref = [0, 0]; tl = time.time()
    for (i, gt, n, ex) in items:
        LG[i] = {}; ST[i] = {}
        for k in range(n):
            g0 = read(i, k); LG[i][f'r0@o{k}'] = r4(g0); nref[0] += int(LG[i][f'r0@o{k}'] == ref(i, k)); nref[1] += 1
            if FIRST[0] and k == 0:
                gz, _ = with_alpha(0.0, lambda: read(i, k)); SM.setdefault('alpha0_equal_r0', [0, 0]); SM['alpha0_equal_r0'][0] += int(torch.equal(gz, g0)); SM['alpha0_equal_r0'][1] += 1
            for a in ALPHAS:
                g, st = with_alpha(a, lambda: read(i, k)); LG[i][f'{TAG(a)}@o{k}'] = r4(g); ST[i].setdefault(TAG(a), []).append(st)
    tread = time.time() - tl
    SM['r0_equal_ref'] = f'{nref[0]}/{nref[1]}'; SM['mask_outside_store'] = FILT['chk'][0]; SM['prob_sum_maxerr'] = FILT['chk'][1]
    if 'alpha0_equal_r0' in SM: SM['alpha0_equal_r0'] = '%d/%d' % tuple(SM['alpha0_equal_r0'])
    if MODE == 'lvb' and FIRST[0]:
        o = {x['id']: x for x in map(json.loads, open(f'{B}/results/r130/lvb/{u}.jsonl')) if x.get('kind') == 'q'} if os.path.exists(f'{B}/results/r130/lvb/{u}.jsonl') else {}
        if o: SM['r0_equal_ovo130'] = f"{sum(int(LG[i][f'r0@o{k}'] == o[i]['lg'][f'r0@o{k}']) for (i, _, n, _) in items for k in range(n))}/{sum(n for (_, _, n, _) in items)}"
    FIRST[0] = False
    rows = [dict(kind='q', id=i, unit=u, gt=gt, n=n, ex=ex, lg=LG[i], st={a: np.mean(np.array(v), 0).round(5).tolist() for a, v in ST[i].items()}) for (i, gt, n, ex) in items]
    if MODE == 'val': rows = [dict(r, is_target=int(r['ex'] == u)) for r in rows]
    meta = dict(kind='unit', unit=u, mode=MODE, lay=[{k_: x[k_] for k_ in ('P', 'old', 'rec')} for x in d['lay']], filt_layers=sorted(FILT['rng']), checks=SM, alphas=ALPHAS,
                nq=len(items), sec_reads=round(tread, 1), total=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, kept_share=d.get('kept_share'))
    with open(f'{OD}/{u}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [meta]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{u}.jsonl.tmp', f'{OD}/{u}.jsonl')
    print('CHECK', u, json.dumps(SM), flush=True); print('UNIT', u, 'q', len(items), 'reads_s', round(tread, 1), 'total', meta['total'], flush=True)
    FILT['chk'] = [0, 0.0]; del cache, d; torch.cuda.empty_cache()
todo = [u for u in UNITS if not os.path.exists(f'{OD}/{u}.jsonl')]
print('MODE', MODE, 'units', len(todo), 'gpu', GPU, flush=True)
for u in todo: one(u)
print('ALL_DONE139', flush=True); sys.stdout.flush(); os._exit(0)
