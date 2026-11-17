"""ovo-137 (2026-11-17, no training): does the question attend to the evidence frames held in the detail store?
System = 'detail store alone' (r0) of ovo-130 / ovo-136: frozen Qwen3.5-2B, B1-like store (m100lib default FACL: layers 3/7/11 hold a
per-KV-head detail store, layers 15/19/23 prefix + recent window only), 512-entry segment section carved out of the store and NOT read,
questions at stream end, original option order (o0).
Entry -> time: the caches in results/r130|r136/lvb_cache keep only the K/V (no token positions), so every video is re-streamed exactly as
m136.live_cache (same Vid / build_inp / vision_all / nsched / nsec / seed) with m111g.stream100b (= m100lib.stream100 verbatim, plus each
layer's kept token positions per KV head 'otok' and the recent-window positions 'rtok'). token -> 1-s chunk via searchsorted on the chunk
starts (m111b rule); chunk k = video second [k, k+1) (frames at k s and k+0.5 s, m38lib.Vid).
Read: one r0 question pass per question (suffix = the cached sid '@o0'); an outer attention wrapper, active only during the pass, computes
softmax(q K^T * scaling + causal mask) in fp32 for every query head of the 6 full-attention layers from the same query / key tensors and
returns the original function's output unchanged. Saved per question x {last = answer position, mean = mean over all suffix queries} x
layer x query head: mass by category (prefix, store visual, store other, recent visual, recent other, suffix) and the store-visual and
recent-visual mass by source second. Plus per layer x KV head the count of kept visual store entries per second and the stream's visual
tokens per second (retention).
Checks: probability sums; live END K/V vs the cached END (bitwise, and per-position cosine); r0 logits vs cache ref r0@o0, ovo-130 / ovo-136
r0@o0 (bitwise and argmax); wrapper on vs off logits (first video, 2 questions).
Output results/r137/lvb/<video>.npz + <video>.json (resume: videos with a .json are skipped)."""
import os, sys, json, time, argparse, threading
ap = argparse.ArgumentParser(); ap.add_argument('--outdir', default='results/r137/lvb'); ap.add_argument('--videos', default=''); ap.add_argument('--smoke', type=int, default=0)
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
import memc as _mc
VTOK = _mc.VTOK
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = json.load(open(f'{B}/data/qsel51.json'))['videos']; SIDX = json.load(open(f'{B}/r47_seed_index.json'))
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
vids = [v for v in args.videos.split(',') if v]; assert vids and all(v in VALL for v in vids)
C130, C136 = f'{B}/results/r130/lvb_cache', f'{B}/results/r136/lvb_cache'
def cpath(v): return f'{C130}/{v}.pt' if os.path.exists(f'{C130}/{v}.pt') else f'{C136}/{v}.pt'
def rd(cache, mp, sid): return [round(float(a), 4) for a in qpass(cache, mp, sid, None, None, lens=False, scorer=lscore)[0]]
assert bool((MG.GATE['g'] == 0).all())
# ---- outer attention wrapper: records the probabilities, returns the inner function's output untouched
IMPL = model.config._attn_implementation; _inner = _m9.ALL_ATTENTION_FUNCTIONS[IMPL]; REC = {'on': False, 'P': {}}
def attn137(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if REC['on'] and _m9.TRN['on'] and li in FULL:
        with torch.no_grad():
            nq, nk = query.shape[2], key.shape[2]; nc = nk - nq; dev = query.device
            i = torch.arange(nq, device=dev)[:, None]; j = torch.arange(nk, device=dev)[None, :]
            m = torch.zeros(nq, nk, dtype=torch.float32, device=dev).masked_fill(j > nc + i, float('-inf'))
            assert _m9.TRN['bias'].get(li) is None
            sc_ = kw.get('scaling', getattr(module, 'scaling', None)); Hq, Hk, d = query.shape[1], key.shape[1], query.shape[-1]; rep = Hq // Hk
            s = torch.matmul(query[0].view(Hk, rep, nq, d).float(), key[0][:, None].float().transpose(-1, -2)) * sc_ + m
            p = torch.softmax(s, -1).reshape(Hq, nq, nk); del s
            REC['P'][li] = (p[:, -1].clone(), p.mean(1), nc)
    return _inner(module, query, key, value, attention_mask, **kw)
_m9.ALL_ATTENTION_FUNCTIONS[IMPL] = attn137
CATS = ('prefix', 'store_vis', 'store_other', 'rec_vis', 'rec_other', 'suffix')
def load_video(v):   # CPU part of m136.live_cache (decode + processor)
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None; return Bc, round(time.time() - t0, 1)
PRE = {}
def prefetch(v):
    def run():
        try: PRE[v] = load_video(v)
        except Exception as e: PRE[v] = e
    th = threading.Thread(target=run, daemon=True); th.start(); return th
FIRST = [True]
@torch.no_grad()
def one(v, th):
    t0 = time.time(); th.join(); Bc, tdec = PRE.pop(v)
    if isinstance(Bc, Exception): raise Bc
    tim = dict(decode=tdec, wait=round(time.time() - t0, 1)); d = torch.load(cpath(v), map_location='cpu', weights_only=False); assert d['video'] == v
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); assert nC == d['nC']; P = S['P']; mp = maxpos(S, nC - 1); assert mp == d['mp']
    t1 = time.time(); VCc = vision_all(S); tim['vision'] = round(time.time() - t1, 1)
    T30 = [tuple(x) for x in d['tiles']]; kends = [b - 1 for a, b in T30]; assert kends == list(d['kends'])
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    t1 = time.time(); cache, lay, st = MG.stream100b(S, int(SIDX[v]), VCc, nsched, nsec); tim['stream'] = round(time.time() - t1, 1); del VCc
    starts = torch.tensor([sp[0] for sp in S['spans']], device=DEV); chunk_of = lambda tok: torch.searchsorted(starts, tok, right=True) - 1
    isvis = (S['ids'] == VTOK)
    SM = {}
    # live END vs cached END
    eq = []; cosmin = []
    for j, li in enumerate(FULL):
        for x_ in (0, 1):
            A_ = (cache.layers[li].keys, cache.layers[li].values)[x_]; Bt = d['END']['kv'][li][x_]
            if tuple(A_.shape) != tuple(Bt.shape): eq.append(False); cosmin.append(None); continue
            Bt = Bt.to(DEV); eq.append(bool(torch.equal(A_, Bt))); cs = Fn.cosine_similarity(A_.float(), Bt.float(), dim=-1); cosmin.append(round(float((cs > 0.999).float().mean()), 5))
    SM['END_equal_cache'] = f'{sum(eq)}/{len(eq)}'; SM['END_frac_pos_cos_gt_0.999_min'] = min(c_ for c_ in cosmin if c_ is not None) if any(c_ is not None for c_ in cosmin) else None
    SM['lay_equal_cache'] = all(lay[j]['P'] == d['lay'][j]['P'] and lay[j]['old'] == d['lay'][j]['old'] and lay[j]['rec'] == d['lay'][j]['rec'] for j in range(len(FULL)))
    NKV = cache.layers[FULL[0]].keys.shape[1]; HQ = model.config.text_config.num_attention_heads
    SL = [j for j in range(len(FULL)) if lay[j]['old'] > 0]
    # per entry: source second and visual flag, per layer x KV head
    ENT = {}
    for j in range(len(FULL)):
        ot = lay[j]['otok']; ENT[j] = (chunk_of(ot), isvis[ot]) if ot.shape[1] else None
    RT = lay[0]['rtok']; assert all(torch.equal(lay[j]['rtok'], RT) for j in range(len(FULL))); rch = chunk_of(RT); rvis = isvis[RT]
    r_lo = int(rch.min()); nR = nC - r_lo
    CNT = np.zeros((len(SL), NKV, nC), np.int32)
    for a_, j in enumerate(SL):
        ch, vi = ENT[j]
        for h in range(NKV): CNT[a_, h] = torch.bincount(ch[h][vi[h]], minlength=nC).cpu().numpy()
    VIS_SEC = torch.bincount(chunk_of(torch.nonzero(isvis[:S['spans'][-1][1]]).squeeze(1)), minlength=nC).cpu().numpy().astype(np.int32)
    RCNT = torch.bincount(rch[rvis] - r_lo, minlength=nR).cpu().numpy().astype(np.int32)
    qs = d['qs'][:args.smoke] if args.smoke else d['qs']; nq_ = len(qs)
    MS = np.zeros((nq_, 2, len(SL), HQ, nC), np.float32); MR = np.zeros((nq_, 2, len(FULL), HQ, nR), np.float32); CAT = np.zeros((nq_, 2, len(FULL), HQ, len(CATS)), np.float32)
    LG = {}; psum_err = 0.0; t1 = time.time()
    try:
        for qi, i in enumerate(qs):
            sid = d['sid'][f'{i}@o0'].to(DEV); REC['P'] = {}; REC['on'] = True
            try: LG[i] = rd(cache, mp, sid)
            finally: REC['on'] = False
            for j, li in enumerate(FULL):
                pl, pm, nc = REC['P'][li]; Pp, no, nr = lay[j]['P'], lay[j]['old'], lay[j]['rec']; assert nc == Pp + no + nr
                for w, p in enumerate((pl, pm)):
                    psum_err = max(psum_err, float((p.sum(-1) - 1).abs().max()))
                    CAT[qi, w, j, :, 0] = p[:, :Pp].sum(-1).cpu().numpy(); CAT[qi, w, j, :, 5] = p[:, nc:].sum(-1).cpu().numpy()
                    pr = p[:, Pp + no:nc]; CAT[qi, w, j, :, 3] = (pr * rvis[None]).sum(-1).cpu().numpy(); CAT[qi, w, j, :, 4] = (pr * (~rvis)[None]).sum(-1).cpu().numpy()
                    rm = torch.zeros(HQ, nR, device=DEV); rm.index_add_(1, (rch - r_lo)[rvis], pr[:, rvis]); MR[qi, w, j] = rm.cpu().numpy()
                    if no:
                        ps = p[:, Pp:Pp + no]; ch, vi = ENT[j]; a_ = SL.index(j); sm = torch.zeros(HQ, nC, device=DEV)
                        for hq in range(HQ):
                            h = hq // (HQ // NKV); sm[hq].index_add_(0, ch[h][vi[h]], ps[hq][vi[h]])
                            CAT[qi, w, j, hq, 1] = float(ps[hq][vi[h]].sum()); CAT[qi, w, j, hq, 2] = float(ps[hq][~vi[h]].sum())
                        MS[qi, w, a_] = sm.cpu().numpy()
            REC['P'] = {}
    finally: REC['on'] = False
    tim['reads'] = round(time.time() - t1, 1); SM['prob_sum_maxerr'] = psum_err
    SM['cat_sum_maxerr'] = float(np.abs(CAT.sum(-1) - 1).max())
    if FIRST[0]:
        SM['wrapper_off_equal'] = f"{sum(int(rd(cache, mp, d['sid'][f'{i}@o0'].to(DEV)) == LG[i]) for i in qs[:2])}/2"; FIRST[0] = False
    SM['r0_equal_cache_ref'] = f"{sum(int(LG[i] == d['ref'][i]['r0@o0']) for i in qs)}/{nq_}"; SM['r0_argmax_equal_cache_ref'] = f"{sum(int(np.argmax(LG[i]) == np.argmax(d['ref'][i]['r0@o0'])) for i in qs)}/{nq_}"
    for tag, f in (('ovo130', f'{B}/results/r130/lvb/{v}.jsonl'), ('ovo136', f'{B}/results/r136/lvb/{v}.jsonl')):
        if os.path.exists(f):
            o = {x['id']: x for x in map(json.loads, open(f)) if x.get('kind') == 'q'}
            SM[f'r0_equal_{tag}'] = f"{sum(int(LG[i] == o[i]['lg']['r0@o0']) for i in qs)}/{nq_}"; SM[f'r0_argmax_equal_{tag}'] = f"{sum(int(np.argmax(LG[i]) == np.argmax(o[i]['lg']['r0@o0'])) for i in qs)}/{nq_}"
    np.savez_compressed(f'{OD}/{v}.npz.tmp.npz', MS=MS, MR=MR, CAT=CAT, CNT=CNT, VIS_SEC=VIS_SEC, RCNT=RCNT)
    meta = dict(video=v, nC=nC, P=P, mp=mp, r_lo=r_lo, store_layers=[FULL[j] for j in SL], layers=list(FULL), NKV=NKV, HQ=HQ, cats=CATS, tiles=T30, G=d['G'], qs=qs,
                q={str(i): dict(task=QALL[i]['task'], gt=QALL[i]['gt'], ev_a=QALL[i]['ev_a'], ev_b=QALL[i]['ev_b'], ev_groups=d['meta'][i]['ev_groups'], lg=LG[i]) for i in qs},
                lay=[{k_: lay[j][k_] for k_ in ('P', 'old', 'rec')} for j in range(len(FULL))], cache=cpath(v), cache_job=d['job'], cache_gpu=d['gpu'], checks=SM, sec=tim,
                gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    os.replace(f'{OD}/{v}.npz.tmp.npz', f'{OD}/{v}.npz'); json.dump(meta, open(f'{OD}/{v}.json.tmp', 'w')); os.replace(f'{OD}/{v}.json.tmp', f'{OD}/{v}.json')
    print('CHECK', v, json.dumps(SM), flush=True)
    print(v, 'nC', nC, 'q', nq_, 'sec', tim, 'right_o0', sum(int(np.argmax(LG[i]) == QALL[i]['gt']) for i in qs), 'total', meta['total'], flush=True)
    del cache, S, d, ENT; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
todo = [v for v in vids if not os.path.exists(f'{OD}/{v}.json')]
print('videos', todo, 'gpu', GPU, flush=True)
TH = {}
if todo: TH[todo[0]] = prefetch(todo[0])
for n_, v in enumerate(todo):
    if n_ + 1 < len(todo): TH[todo[n_ + 1]] = prefetch(todo[n_ + 1])
    one(v, TH.pop(v))
print('ALL_DONE137', flush=True); sys.stdout.flush(); os._exit(0)
