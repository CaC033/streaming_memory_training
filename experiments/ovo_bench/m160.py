"""ovo-160 (2026-11-23): DeltaS (our 2B implementation, as ovo-156 DSorig) on Video-MME (900 videos, 2,700 q, no subtitles). Code = m153.py with
only: one stream 'DS' (chunk score = mean over the linear-attention layers of ||S_after - S_before||_F / ||S_before||_F, shared by the chunk's tokens;
4 equal arrival-time spans, equal quota, rest to the highest scores; all six full-attention layers at 1x, M = 8,192); no later-use attention scoring;
no segment writes or segment reads. Original m153 docstring follows."""
"""ovo-153 (2026-11-20, no training): Video-MME, all 900 videos / 2,700 MC (short / medium / long, no subtitles; user 2026-11-20: full benchmark), questions at the video end. Code = m152.py (ovo-152, incl. its budget-check patch) with: question file
data/videomme/vmme_stream.jsonl (all tracks); tiles results/r153/tiles; two streams only (user 2026-11-20): full = full KV, and the best-version
stream, whose r0 read (segment section carved out, not read) is the store-alone row at equal bytes. m152 docstring follows."""
"""ovo-152 (2026-11-19, no training): OVO-Bench backward + real-time (data/ovo_mcq_rtbt.jsonl, 1,468 MC, 512 videos) on Qwen3.5-2B. Each question is
asked at its own time: the stream runs to the video's last question time and at chunk nvis(realtime)-1 the questions of that time are read from the
current cache (the stream is causal, so this equals streaming up to that time). Per video, three streams (m100lib.stream100, unchanged):
  full = full KV (all 6 full-attention layers keep everything: facl 1, no budget)
  b1   = detail store alone (B1: layers 3/7/11 at 2x budget, 8K per layer on average, frozen later-use score), nsec = 0
  sys  = B1 with the segment section carved out of the budget (as m149) -> r0 (store alone, carved) + X own (T002 projector + ovo-145
         LoRA, prefix-state writes at the stream positions, separate softmax x gate 0.2, segments completed by the question time, <= 51 groups)
Prompt = LVBench prompt with letters A-E; scores = 5 letter scores (m90lib.lscore5), answer = argmax over the question's n options. Orders:
cyclic rotations k = 0 .. min(n, 4) - 1; main score = original order. No other-video control (user 2026-11-19: other benchmarks run baselines + best version only).
Tiles: results/r153/tiles (m152w.py). Smoke: --smoke N."""
import os, sys, json, time, argparse
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r160/vmme'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--only8k', type=int, default=0); ap.add_argument('--vlist', default=''); ap.add_argument('--gpu', default='')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
QALL.clear(); QALL.update({x['id']: x for x in map(json.loads, open(f'{B}/data/videomme/vmme_stream.jsonl'))})
OD = f'{B}/{args.outdir}'; os.makedirs(OD, exist_ok=True); TLD = f'{B}/results/r153/tiles'; STEM = lambda v: v
GPU = torch.cuda.get_device_name(0); JOB = os.environ.get('SLURM_JOB_ID', ''); NODE = os.environ.get('SLURMD_NODENAME', '')
VALL = sorted({QALL[i]['video_rel'] for i in QALL})
need = {v: max(nvis(QALL[i]['realtime']) for i in QALL if QALL[i]['video_rel'] == v) for v in VALL}
order = sorted(VALL, key=lambda v: (-need[v], v)); load_ = [0] * args.nparts; assign = [[] for _ in range(args.nparts)]
for v in order: j = int(np.argmin(load_)); assign[j].append(v); load_[j] += need[v]
vids = [sorted([v for v in VALL if need[v] >= 120], key=lambda v: need[v])[0]] if args.smoke else assign[args.part]
qof = lambda v: sorted(i for i in QALL if QALL[i]['video_rel'] == v)
PRJ = load_proj100(f'{B}/results/r135/returns/T002/stage1/final.pt'); PRJ.eval()
st_ = torch.load(f'{B}/results/r145/L/final.pt', map_location='cpu', weights_only=False); LSD = {k: t.float().to(DEV) for k, t in st_['lora'].items()}; assert LZ.load(LSD) == 24
assert bool((MG.GATE['g'] == 0).all()); GV = 0.2
INSTR_ = "\nAnswer with the option's letter from the given choices directly."
def sfx(x): return torch.tensor(proc.tokenizer.encode('\n' + x['question'] + '\n' + '\n'.join(f'{"ABCDE"[j]}. {o}' for j, o in enumerate(x['options'])) + INSTR_ + post_q, add_special_tokens=False), device=DEV)
def rd(cache, mp, sid, E=None, BZ=None): return [round(float(a), 4) for a in qpass(cache, mp, sid, E, BZ, lens=False, scorer=_m9.lscore5)[0]]
def rot(x, k): n = len(x['options']); return dict(x, options=x['options'][k:] + x['options'][:k], gt=(x['gt'] - k) % n)
with torch.no_grad(): cq = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
KVQ = {li: (cq.layers[li].keys.detach().clone(), cq.layers[li].values.detach().clone()) for li in FULL}; STQ = lin_states(cq); NQ = {li: KVQ[li][0].shape[2] for li in FULL}
def resetq(): set_kv(cq, {li: KVQ[li] for li in FULL}); set_lin(cq, STQ)
@torch.no_grad()
def write_pre(soft, pos0):   # m149 / m130 write_pre verbatim
    resetq(); e = torch.cat([EV[:1], soft, EV[1:]])[None]; p = (pos0 + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    with LZ.on(): lm(inputs_embeds=e, position_ids=p, past_key_values=cq, use_cache=True)
    E = {li: (cq.layers[li].keys[:, :, NQ[li]:].clone(), cq.layers[li].values[:, :, NQ[li]:].clone()) for li in FULL}; resetq(); return E
# ovo-152 patch (2026-11-19): stream100 verbatim except the equal-bytes check. A question in the first ~10 s can see a finished segment before any entry
# has left the recent window, so nothing can be carved for it; the check is relaxed to the hard cap (6 layers x MBUD) and the overshoot is recorded.
import inspect, m100lib as _m100
_src = inspect.getsource(_m100.stream100).replace('def stream100', 'def stream152').replace("assert tot <= btot, ('budget', k, tot, btot)", "assert tot <= max(btot, NL * MBUD), ('budget', k, tot, btot)")
assert 'max(btot, NL * MBUD)' in _src; exec(_src, _m100.__dict__); stream100 = _m100.stream152
# 2026-11-20 (user chose A): add the ovo-154 8K baselines in the same job. Brec = keep newest, Brand = random keep; only the retention score of entries
# leaving the recent window changes (RETSC, verbatim from m154.py). mode 'score' returns the frozen later-use score unchanged, so full / r0 are as before.
RETS = {'mode': 'score'}
def RETSC(ru, lv, NKV):
    if RETS['mode'] == 'recent': return lv[None].expand(NKV, -1).float()
    if RETS['mode'] == 'rand': return torch.rand(NKV, len(lv), device=DEV)
    return ru
NBUCK = 4
def bsel(sc, ch, cap):
    out = []
    for h in range(sc.shape[0]):
        s_, c_ = sc[h], ch[h]; keepm = torch.zeros(len(s_), dtype=torch.bool, device=s_.device)
        t0, t1 = float(c_.min()), float(c_.max()) + 1.0; edges = torch.linspace(t0, t1, NBUCK + 1, device=s_.device)
        bk = torch.bucketize(c_.float(), edges[1:-1], right=True); q = cap // NBUCK
        for jb in range(NBUCK):
            ix = (bk == jb).nonzero().squeeze(1)
            if len(ix): keepm[ix[s_[ix].argsort(descending=True)[:q]]] = True
        left = cap - int(keepm.sum())
        if left > 0:
            rest = (~keepm).nonzero().squeeze(1); keepm[rest[s_[rest].argsort(descending=True)[:left]]] = True
        out.append(keepm.nonzero().squeeze(1))
    return torch.stack(out)
_srcD = _src.replace('def stream152', 'def stream160')
for a_, b_ in (("    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}\n", "    st = dict(over_base_max=-10 ** 9, n_evict=0); vc = {f: 0 for f in set(FACL_) if f > 0}\n    LIN = [i for i in range(len(cache.layers)) if getattr(cache.layers[i], 'recurrent_states', None) is not None]; assert len(LIN) == len(cache.layers) - NL, ('LIN', len(LIN))\n    dch = torch.zeros(nC, device=DEV); pchk = torch.full((S['spans'][-1][1],), -1, dtype=torch.long, device=DEV)\n    for k_, (a_s, b_s) in enumerate(S['spans']): pchk[a_s:b_s] = k_\n"),
               ("        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a\n", "        Sb = {i: cache.layers[i].recurrent_states.clone() for i in LIN}\n        cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; S['VC'].pop(k, None); L = b - a\n        dch[k] = min(float(torch.stack([(cache.layers[i].recurrent_states.float() - Sb[i].float()).norm() / Sb[i].float().norm().clamp_min(1e-12) for i in LIN]).mean()), 1e9); del Sb\n"),
               ("            if FACL_[j] == 0: continue\n            a_ = att_(", "            if True: continue   # DeltaS: no attention scoring\n            a_ = att_("),
               ("            cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)", "            cscr = torch.cat([oscr[j], dch[rchk[:nf]][None].expand(NKV, -1)], 1)"),
               ("                ki = cscr.topk(capj, dim=1).indices if capj > 0", "                ki = bsel(cscr, pchk[ctok], capj) if capj > 0"),
               ("    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]", "    st['dch_mean'] = round(float(dch.mean()), 5); st['dch_std'] = round(float(dch.std()), 5)\n    lay = [dict(P=P, old=int(otok[j].shape[1]), rec=len(rtok)) for j in range(NL)]")):
    assert _srcD.count(a_) == 1, a_[:60]; _srcD = _srcD.replace(a_, b_)
_m100.bsel = bsel; exec(_srcD, _m100.__dict__); streamDS = _m100.stream160
_src4 = _src.replace('def stream152', 'def stream154').replace('cscr = torch.cat([oscr[j], ruse[j][:, :nf]], 1)', 'cscr = torch.cat([oscr[j], RETSC(ruse[j][:, :nf], lv, NKV)], 1)')
assert 'RETSC(' in _src4 and 'max(btot, NL * MBUD)' in _src4; _m100.RETSC = RETSC; exec(_src4, _m100.__dict__); stream100 = _m100.stream154
FIRST = [True]
def one(v):
    t0 = time.time(); V = Vid(v, all_frames=True); assert V.nC == need[v]; Bc = build_inp(V.arr, list(range(V.nC)), V.nC); V.arr = None
    S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; tim = {}; VCc = vision_all(S); tim['prep'] = round(time.time() - t0, 1)
    qs = qof(v)[:args.smoke] if args.smoke else qof(v); LG = {i: {} for i in qs}; SM = {}
    KQ = {}
    for i in qs: KQ.setdefault(nvis(QALL[i]['realtime']) - 1, []).append(i)
    NO = {i: min(len(QALL[i]['options']), 4) for i in qs}; SID = {(i, k): sfx(rot(QALL[i], k)) for i in qs for k in range(NO[i])}
    z = np.load(f'{TLD}/{STEM(v)}.npz'); T30 = [(int(a), int(b)) for a, b in z['tiles']]; kends = [b - 1 for a, b in T30]; nT = len(kends)
    u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TLD}/{STEM(u)}.npz')['tile'].astype(np.float32); io = [min(int(t * len(Wu) / nT), len(Wu) - 1) for t in range(nT)]
    with torch.no_grad(): SOFT = {'own': PRJ(torch.from_numpy(z['tile'].astype(np.float32)).to(DEV))}
    TPOS = [maxpos(S, ke) + 1 for ke in kends]; t1 = time.time()
    RAW = {}; tim['prefix_writes'] = 0.0   # ovo-160: no segment path   # user 2026-11-19: baselines + best version only, no other-video control
    def reads(name, k, cache, seg=False):
        mp = maxpos(S, k); nTk = sum(1 for ke in kends if ke <= k); SEC = None
        if seg and nTk > 0:
            G = groups_for(nTk); SEC = {s_: sec_mean({li: torch.cat([RAW[s_][t][li][0] for t in range(nTk)]) for li in FULL}, {li: torch.cat([RAW[s_][t][li][1] for t in range(nTk)]) for li in FULL}, G) for s_ in RAW}
        for i in KQ.get(k, []):
            LG[i]['nseg'] = nTk
            for kk in range(NO[i]):
                LG[i][f'{name}@o{kk}'] = rd(cache, mp, SID[(i, kk)])
                if seg:
                    MG.GATE['g'].data.fill_(GV)
                    try:
                        for s_ in ('own',): LG[i][f'g{GV}:X:P:{s_}@o{kk}'] = rd(cache, mp, SID[(i, kk)], *SEC[s_]) if SEC is not None else LG[i][f'{name}@o{kk}']
                    finally: MG.GATE['g'].data.zero_()
    with torch.no_grad():
        for name, facl, nsched, nsec, seg in [('DS', [1] * len(FULL), [min(MBUD, S['spans'][k][1]) for k in range(nC)], [0] * nC, False)]:
            t1 = time.time()
            def hook(k, cache, name=name, seg=seg):
                if k in KQ: reads(name, k, cache, seg)
            cache, lay, st = streamDS(S, 0, VCc, nsched, nsec, hook=hook, facl=facl); tim[f'stream_{name}'] = round(time.time() - t1, 1)
            SM['DS_old_per_layer'] = [d['old'] for d in lay]; SM['DS_evictions'] = st['n_evict']; SM['dch_mean'] = st['dch_mean']; SM['dch_std'] = st['dch_std']
            del cache; torch.cuda.empty_cache()
    if FIRST[0]: SM['pass'] = bool(SM['dch_std'] > 0 and all(len(LG[i]) > 0 for i in qs)); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], track=QALL[i]['track'], gt=QALL[i]['gt'], n_opt=len(QALL[i]['options']), realtime=QALL[i]['realtime'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, P=P, sec=tim, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{STEM(v)}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{STEM(v)}.jsonl.tmp', f'{OD}/{STEM(v)}.jsonl')
    ok = lambda r, k: int(np.argmax(r['lg'][k + '@o0'][:r['n_opt']]) == r['gt'])
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(ok(r, k) for r in rows) for k in ('DS',) if k + '@o0' in rows[0]['lg']}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
if args.vlist:   # fill pass: videos answered before the 8K baselines were added, rerun Brec/Brand only on the same GPU type
    VL = [l.strip() for l in open(args.vlist) if l.strip()]; vids = VL[args.part::args.nparts]; assert args.only8k and args.gpu in GPU, ('fill', GPU, args.gpu)
print('videos', len(vids), flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{STEM(v)}.jsonl'): one(v)
print('ALL_DONE160', flush=True); sys.stdout.flush(); os._exit(0)
