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
ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--outdir', default='results/r153/vmme'); ap.add_argument('--smoke', type=int, default=0); ap.add_argument('--only8k', type=int, default=0); ap.add_argument('--vlist', default=''); ap.add_argument('--gpu', default='')
ap.add_argument('--qdenoise', action='store_true', help='Opt-in read-side mid-depth differential Q-Denoise + causal CR gate on r0 store-only read (default off)')
ap.add_argument('--qdenoise-mode', choices=('hard', 'soft', 'bayes_kl_gated', 'bayes_logprior'), default='hard', help='Read-side Q-Denoise mode: hard (Top-k gather), soft (3-tier bias), bayes_kl_gated (zero-tuning KL-gated log-prior), bayes_logprior')
ap.add_argument('--qdenoise-keep-ratio', type=float, default=0.10, help='Fraction of stored old-memory tokens retained per KV head in Stage B (hard mode)')
ap.add_argument('--qdenoise-min-cr', type=float, default=10.0, help='Causal online compression-ratio gate CR=L_stream/(L_old+L_rec) for hard/soft modes; 0 disables')
ap.add_argument('--qdenoise-min-old', type=int, default=2048, help='Minimum stored old-memory length required to trigger hard/soft Q-Denoise')
args = ap.parse_args(); sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m104lib import *
import m110lora as LZ
LZ.install(lm, FULL)
import m111g as MG
import m90lib as _m9
from qdenoise_opt import QDenoiseConfig, QDenoiseProbeController, build_tok2chunk_table, compute_content_len, read_with_qdenoise
QD_CFG = QDenoiseConfig(enabled=args.qdenoise, mode=args.qdenoise_mode, keep_ratio=args.qdenoise_keep_ratio, min_cr_trigger=args.qdenoise_min_cr, min_old_trigger=args.qdenoise_min_old)
QD_PROBE = QDenoiseProbeController()
if QD_CFG.enabled:
    _att153_prev = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
    def _attn153_qd(module, query, key, value, attention_mask, **kw):
        li = getattr(module, 'layer_idx', None)
        if QD_PROBE.active and li in FULL:
            return QD_PROBE.handle_attention(module, query, key, value, _m9.m78lib._sdpa, scaling=kw.get('scaling', getattr(module, 'scaling', None)))
        if _m9.TRN['on'] and QD_PROBE.has_bias(li):
            _m9.TRN['calls'] += 1
            return QD_PROBE.handle_bias_attention(module, query, key, value, _m9.m78lib._sdpa, scaling=kw.get('scaling', getattr(module, 'scaling', None)))
        return _att153_prev(module, query, key, value, attention_mask, **kw)
    _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = _attn153_qd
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
    RAW = {s_: [write_pre(SOFT[s_][t], TPOS[t]) for t in range(nT)] for s_ in ('own',)}; tim['prefix_writes'] = round(time.time() - t1, 1)   # user 2026-11-19: baselines + best version only, no other-video control
    t2c = build_tok2chunk_table(S['spans'], int(S['spans'][-1][1]), DEV) if QD_CFG.enabled else None
    def reads(name, k, cache, seg=False, meta_out=None):
        mp = maxpos(S, k); nTk = sum(1 for ke in kends if ke <= k); SEC = None
        if seg and nTk > 0:
            G = groups_for(nTk); SEC = {s_: sec_mean({li: torch.cat([RAW[s_][t][li][0] for t in range(nTk)]) for li in FULL}, {li: torch.cat([RAW[s_][t][li][1] for t in range(nTk)]) for li in FULL}, G) for s_ in RAW}
        for i in KQ.get(k, []):
            LG[i]['nseg'] = nTk
            for kk in range(NO[i]):
                LG[i][f'{name}@o{kk}'] = rd(cache, mp, SID[(i, kk)])
                if QD_CFG.enabled and name == 'r0' and meta_out is not None:
                    qx = rot(QALL[i], kk); sid_ik = SID[(i, kk)]
                    cnt_txt = '\n' + qx['question'] + '\n' + '\n'.join(f'{"ABCDE"[j]}. {o}' for j, o in enumerate(qx['options']))
                    clen_ik = compute_content_len(proc.tokenizer, cnt_txt, len(sid_ik))
                    lay_k = [dict(P=meta_out['P'], old=int(meta_out['otok'][j].shape[1]), rec=meta_out['n_rec']) for j in range(len(FULL))]
                    LG[i][f'r0_qdenoise@o{kk}'] = read_with_qdenoise(
                        QD_CFG, QD_PROBE, lm, EMB, cache, mp, sid_ik, clen_ik,
                        FULL, lay_k, meta_out['otok'], meta_out['oscr'], t2c, k + 1,
                        meta_out['total_seq_len'], kv_of, set_kv, lin_states, set_lin, rd,
                        question_stem=qx['question'], num_hidden_layers=len(lm.layers),
                    )
                if seg:
                    MG.GATE['g'].data.fill_(GV)
                    try:
                        for s_ in ('own',): LG[i][f'g{GV}:X:P:{s_}@o{kk}'] = rd(cache, mp, SID[(i, kk)], *SEC[s_]) if SEC is not None else LG[i][f'{name}@o{kk}']
                    finally: MG.GATE['g'].data.zero_()
    with torch.no_grad():
        for name, facl, nsched, nsec, seg in [x for x in (('full', [1] * len(FULL), [10 ** 12] * nC, [0] * nC, False),                                               ('r0', None, [min(MBUD, S['spans'][k][1]) for k in range(nC)], nsec_schedule(kends, nC, GWS, GMAX * GWS), True), ('Brec', None, [min(MBUD, S['spans'][k][1]) for k in range(nC)], [0] * nC, False), ('Brand', None, [min(MBUD, S['spans'][k][1]) for k in range(nC)], [0] * nC, False)) if (not args.only8k or x[0] in ('Brec', 'Brand'))]:
            t1 = time.time(); RETS['mode'] = {'Brec': 'recent', 'Brand': 'rand'}.get(name, 'score')
            meta_r0 = {} if (QD_CFG.enabled and name == 'r0') else None
            def hook(k, cache, name=name, seg=seg, meta_r0=meta_r0):
                if k in KQ: reads(name, k, cache, seg, meta_out=meta_r0)
            cache, lay, st = stream100(S, 0, VCc, nsched, nsec, hook=hook, facl=facl, meta_out=meta_r0); tim[f'stream_{name}'] = round(time.time() - t1, 1)
            if name == 'r0': SM['r0_over_base_max'] = st['over_base_max']
            if name == 'full': SM['full_old_per_layer'] = [d['old'] for d in lay]; SM['full_evictions'] = st['n_evict']
            del cache; torch.cuda.empty_cache()
    if FIRST[0]: SM['pass'] = bool(SM.get('full_evictions', 0) == 0); print('CHECK', json.dumps(SM), flush=True); FIRST[0] = False
    rows = [dict(kind='q', id=i, video=v, task=QALL[i]['task'], track=QALL[i]['track'], gt=QALL[i]['gt'], n_opt=len(QALL[i]['options']), realtime=QALL[i]['realtime'], lg=LG[i]) for i in qs]
    vrow = dict(kind='video', video=v, other=u, nC=nC, nT=nT, P=P, sec=tim, smoke=SM, gb_peak=round(torch.cuda.max_memory_allocated() / 1e9, 1), gpu=GPU, job=JOB, node=NODE, total=round(time.time() - t0, 1))
    with open(f'{OD}/{STEM(v)}.jsonl.tmp', 'w') as fo:
        for r_ in rows + [vrow]: fo.write(json.dumps(r_) + '\n')
    os.replace(f'{OD}/{STEM(v)}.jsonl.tmp', f'{OD}/{STEM(v)}.jsonl')
    ok = lambda r, k: int(np.argmax(r['lg'][k + '@o0'][:r['n_opt']]) == r['gt'])
    print(v, 'chunks', nC, 'q', len(qs), 'sec', tim, 'total', round(time.time() - t0, 1), 'right_o0', {k: sum(ok(r, k) for r in rows) for k in ('full', 'r0', 'r0_qdenoise', 'g0.2:X:P:own', 'Brec', 'Brand') if k + '@o0' in rows[0]['lg']}, flush=True)
    del S; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
if args.vlist:   # fill pass: videos answered before the 8K baselines were added, rerun Brec/Brand only on the same GPU type
    VL = [l.strip() for l in open(args.vlist) if l.strip()]; vids = VL[args.part::args.nparts]; assert args.only8k and args.gpu in GPU, ('fill', GPU, args.gpu)
print('videos', len(vids), flush=True)
for v in vids:
    if not os.path.exists(f'{OD}/{STEM(v)}.jsonl'): one(v)
print('ALL_DONE153', flush=True); sys.stdout.flush(); os._exit(0)
