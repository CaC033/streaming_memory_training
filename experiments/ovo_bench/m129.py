"""ovo-129 (2026-11-16): train the segment K/V LoRA with MANY segments present (no detail store, no video stream), projector frozen
(results/r125/B2/final.pt). Everything of the offline convention is reused unchanged through the m118.py snapshot (results/r129/m118_snapshot.py,
--mode lib; through it the m117 definitions): each segment is written separately from the prompt-prefix state as <|vision_start|> + 8 soft tokens +
<|vision_end|> = 10 K/V entries in the 6 full-attention layers, the segment at window index t at slot t (positions QMP+1+10t .. QMP+10+10t); the
question / sentence prompt follows all n slots (from position QMP+10n+1); entries sit in the ordinary single softmax. LoRA = m110lora rank 16,
alpha 16, k_proj / v_proj of layers 3/7/11/15/19/23, active only in the segment writes; trained from scratch (A re-initialised by m118.lora_reinit,
generator seed 110; B = 0).
One training sample = a window of n consecutive 30-s segments of one stream, n uniform in [--nmin, --nmax] (5..51), no merging.
 (1) sentence finding (Vript: ovo-104's 150 streams / 11,568 segments, results/r125/segs.json without stream v0150; sentences and WeMM text vectors
     of ovo-125): a segment j of the window (uniform) and one of its description sentences (uniform), kept only if the sentence's WeMM text cosine
     with segment j exceeds its cosine with every other segment of the window by >= --margin (0.05); rejected draws are redrawn for the same n.
     Prompt (verbatim): '\n' + INSTR_S + chat-template assistant start, the sentence follows as the continuation, teacher-forced.
     L_find = mean token cross-entropy of the sentence (true window) + softplus(-(LL_true - LL_swap)), LL = summed token log-likelihood of the
     sentence; swap = the same window with segment j replaced (same slot) by a segment of ANOTHER source video. Amendment (lead, 2026-11-16,
     before training): the swap segment is the WeMM-most-similar segment (segment-vector cosine with segment j) among the segments of other
     source videos whose WeMM cosine with the target sentence is below the true segment's cosine - margin (so the swap does not match the
     sentence); --swap rand restores the random other-video segment (used only for the LoRA = 0 comparison in --mode swap0).
 (2) hard-question QA (VideoMarathon, the ovo-118 training questions and streams; only questions whose question-only read in the original option
     order is wrong, results/r129/qonly_train.json): the window contains all evidence segments of the question; random cyclic option order.
     L_qa = -log p(correct letter | window) (softmax over the question's option letters) + KL(p_question-only || p_window-with-evidence-swapped)
     (the ovo-118 form); swap = the evidence segment(s) replaced at their slots by consecutive segments of a random different training video;
     question-only = the same prompt with no entries at the SAME position (no grad).
 loss per update = mean over --bs_s sentence samples of L_find + mean over --bs_q QA samples of L_qa (all weights 1).
AdamW lr 1e-4, weight decay 0.01, warm-up 10, cosine to 0.1x, clip 1.0 (as ovo-118). Batched forward for training only (sections right-padded and
masked in a batched explicit attention, attn129); validation and evaluation read one prompt at a time with the m117 reference functions.
Validation every --val_every updates (val_step<N>.pt saved each time): (a) sentence finding on the 17 Vript validation streams (ovo-124's 600
segments with one sentence each, the same filter, fixed draw): share with LL_true > LL_swap; (b) the 209 validation questions with ALL segments of
their validation stream present, unmerged (own / partner stream mapped by proportion / question only), original option order.
--mode eval (one read at a time; LoRAs --loras name=path,...; projector B2 for all): ev = evidence-only single-segment read (m118.eval_single,
the ovo-126 setup) on LVBench 314 and validation 209; ms = multi-segment, no detail store: LVBench (U) first 51 segments unmerged for the questions
whose evidence ends by 1,530 s, (M) all segments merged to <= 51 groups by the system rule (m104lib.groups_for + sec_mean), 314 questions; other =
next video of qsel51 mapped by proportion; validation 209 all segments unmerged. Probe (original order, own read): attention of the last prompt
token over the section entries per layer (8 heads averaged), summed per segment / group."""
import os, sys, json, shutil, argparse
ap1 = argparse.ArgumentParser(); ap1.add_argument('--mode', default='train'); ap1.add_argument('--steps', type=int, default=2000); ap1.add_argument('--bs_s', type=int, default=8); ap1.add_argument('--bs_q', type=int, default=8)
ap1.add_argument('--val_every', type=int, default=250); ap1.add_argument('--seed9', type=int, default=129); ap1.add_argument('--margin', type=float, default=0.05); ap1.add_argument('--nmin', type=int, default=5); ap1.add_argument('--nmax', type=int, default=51)
ap1.add_argument('--lr9', type=float, default=1e-4); ap1.add_argument('--loras', default='new=results/r129/L/final.pt,old=results/r126/L/final.pt'); ap1.add_argument('--sets9', default='ev,ms,fv'); ap1.add_argument('--part', type=int, default=0); ap1.add_argument('--nparts', type=int, default=1)
ap1.add_argument('--smoke_n', type=int, default=10); ap1.add_argument('--limit', type=int, default=0); ap1.add_argument('--swap', default='near')
AD = ap1.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); OD = f'{HERE}/results/r129'; os.makedirs(f'{OD}/eval', exist_ok=True); SN = f'{OD}/m118_snapshot.py'
if not os.path.exists(SN): shutil.copyfile(f'{HERE}/m118.py', f'{SN}.{os.getpid()}'); os.replace(f'{SN}.{os.getpid()}', SN)
sys.argv = ['m118.py', '--mode', 'lib', '--out', 'results/r129', '--steps', str(AD.steps)]; __file__ = f'{HERE}/m118.py'
exec(compile(open(SN).read(), SN, 'exec'), globals())
import m106lib as _m6, collections
NODE = os.environ.get('SLURMD_NODENAME', ''); PB2 = f'{B}/results/r125/B2/final.pt'; PROJ['P1'] = load_proj100(PB2).eval(); proj = PROJ['P1']
for p_ in proj.parameters(): p_.requires_grad_(False)
DNB = 'torch' if 'H100' in GPU else 'fla'; NKV = KV0[FULL[0]][0].shape[1]; DH = KV0[FULL[0]][0].shape[-1]; NPRE = N0[FULL[0]]; assert all(N0[li] == NPRE for li in FULL)
INSTR_S = 'Describe one thing that happens in the video in one sentence.'
PS = proc.tokenizer.encode('\n' + INSTR_S + post_q, add_special_tokens=False); _TID = {}
def tid(s):
    if s not in _TID: _TID[s] = proc.tokenizer.encode(s, add_special_tokens=False)
    return _TID[s]
# ---------------- attention: batched explicit attention with per-row section padding (training reads); probe of the last prompt token
R29 = dict(pad=None, probe=None, nb=0)
_prev29 = _m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn129(module, query, key, value, attention_mask, **kw):
    li = getattr(module, 'layer_idx', None)
    if not (_m9.TRN['on'] and li in FULL): return _prev29(module, query, key, value, attention_mask, **kw)
    sc_ = kw.get('scaling', getattr(module, 'scaling', None))
    if R29['pad'] is not None:
        b, Hq, nq, d = query.shape; Hk, nk = key.shape[1], key.shape[2]; nc = nk - nq; rep = Hq // Hk; pad = R29['pad']; assert nc == NPRE + pad.shape[1], (nc, NPRE, pad.shape)
        i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
        m = torch.zeros(nq, nk, dtype=torch.float32, device=query.device).masked_fill(j > nc + i, float('-inf'))
        pm = torch.zeros(b, nk, dtype=torch.float32, device=query.device); pm[:, NPRE:nc] = pm[:, NPRE:nc].masked_fill(pad, float('-inf')); _m9.TRN['calls'] += 1
        s = torch.matmul(query.view(b, Hk, rep, nq, d), key[:, :, None].transpose(-1, -2)).float() * sc_ + m + pm[:, None, None, None, :]
        p = torch.softmax(s, -1); del s
        o = torch.matmul(p.to(value.dtype), value[:, :, None]).reshape(b, Hq, nq, d); return o.transpose(1, 2).contiguous(), None
    if R29['probe'] is not None:
        b, Hq, nq, d = query.shape; Hk = key.shape[1]; rep = Hq // Hk; nc = key.shape[2] - nq; a0 = nc - R29['nb']
        s = torch.matmul(query[:, :, -1:].reshape(b, Hk, rep, 1, d), key[:, :, None].transpose(-1, -2)).float() * sc_; p = torch.softmax(s, -1).reshape(b, Hq, -1)
        R29['probe'][li] = p[0, :, a0:nc].detach().float().mean(0).cpu()
    return _prev29(module, query, key, value, attention_mask, **kw)
_m9.ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn129
def readH(idl, mps, E=None, pad=None):
    """batched read -> final hidden states (b, L, D); rows right-padded with their last token; per-row start positions mps + 1."""
    b = len(idl); L = max(len(t) for t in idl); ids = torch.zeros(b, L, dtype=torch.long, device=DEV)
    for i, t in enumerate(idl): ids[i, :len(t)] = torch.tensor(t, device=DEV); ids[i, len(t):] = t[-1]
    setB(b, E); _m9.TRN['on'] = True; _m9.TRN['bias'] = {}; _m9.TRN['calls'] = 0; R29['pad'] = pad
    try:
        p = (torch.as_tensor(mps, device=DEV)[:, None] + 1 + torch.arange(L, device=DEV)[None]).view(1, b, L).expand(3, b, L)
        H = lm(inputs_embeds=EMB(ids), position_ids=p, past_key_values=TB, use_cache=True).last_hidden_state; assert _m9.TRN['calls'] == NL8, _m9.TRN['calls']
    finally: _m9.TRN['on'] = False; _m9.TRN['bias'] = {}; R29['pad'] = None
    return H
def sent_terms(H, i, nt, tg):
    """row i of H: teacher-forced sentence of nt tokens after the prompt PS -> (mean token CE, summed log-likelihood)."""
    ce = F2.cross_entropy(model.lm_head(H[i, len(PS) - 1:len(PS) - 1 + nt]).float(), torch.tensor(tg, device=DEV), reduction='none'); return ce.mean(), -ce.sum()
@torch.no_grad()
def sent_ll1(mp, tg, E=None):
    """reference one-at-a-time read (m100lib.qpass_seq from the prefix cache c0) -> (mean CE, LL) as floats."""
    reset(c0); ids = torch.tensor(PS + tg[:-1], device=DEV); h = qpass_seq(c0, mp, ids, E, {}) if E is not None else qpass_seq(c0, mp, ids); reset(c0)
    ce = F2.cross_entropy(model.lm_head(h[len(PS) - 1:]).float(), torch.tensor(tg, device=DEV), reduction='none'); return float(ce.mean()), float(-ce.sum())
# ---------------- frozen-format section helpers (m119.py's kv_single / kv_batched / flat / merged, with this projector)
@torch.no_grad()
def kv_single(W, slots):
    soft = proj(torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(DEV)); Ks = [write1(soft[j], int(s), True) for j, s in enumerate(slots)]
    return {li: (torch.cat([e[li][0] for e in Ks]), torch.cat([e[li][1] for e in Ks])) for li in FULL}
@torch.no_grad()
def kv_batched(W, slots, chunk=64):
    out = {li: ([], []) for li in FULL}; slots = list(slots)
    for a in range(0, len(W), chunk):
        K = writeX(proj(torch.from_numpy(np.ascontiguousarray(W[a:a + chunk], dtype=np.float32)).to(DEV)), slots[a:a + chunk], True)
        for li in FULL: out[li][0].append(K[li][0]); out[li][1].append(K[li][1])
    return {li: (torch.cat(out[li][0]), torch.cat(out[li][1])) for li in FULL}
def flat(KV, n=None): return {li: tuple(T[:n].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in KV[li]) for li in FULL}
def merged(KV, G): return sec_mean({li: KV[li][0] for li in FULL}, {li: KV[li][1] for li in FULL}, G)[0]
# ---------------- data: Vript sentences
def vript_data():
    D = json.load(open(f'{B}/results/r125/segs.json')); SE = json.load(open(f'{B}/results/r125/sents.json')); E = np.zeros((len(SE), 2048), np.float32)
    for p in (0, 1): E[p::2] = np.load(f'{B}/results/r125/wemm_text_part{p}of2.npy')
    E /= np.linalg.norm(E, axis=1, keepdims=True); SEG = [x for x in D['segs'] if x['stream'] != 'v0150']; assert len(SEG) == 11568, len(SEG); TWr, TWn, OWN, VID = {}, {}, {}, {}
    for x in SEG:
        s = x['stream']
        if s not in TWr: TWr[s] = np.load(f'{B}/results/r104/tiles/{s}.npz')['tile'].astype(np.float32); TWn[s] = TWr[s] / np.linalg.norm(TWr[s], axis=1, keepdims=True)
        OWN[(s, x['t'])] = x['own']; VID[(s, x['t'])] = x['video']
    ST = sorted(TWr); assert len(ST) == 150 and sum(len(TWr[s]) for s in ST) == 11568
    POOL = [(x['stream'], x['t'], x['video']) for x in SEG]; WA = np.stack([TWn[s][t] for s, t, v in POOL]); vids_ = sorted({v for _, _, v in POOL}); VA_ = np.array([vids_.index(v) for _, _, v in POOL])
    return dict(E=E, SE=SE, TWr=TWr, TWn=TWn, OWN=OWN, VID=VID, ST=ST, POOL=POOL, WA=WA, VA=VA_, ROW={(s, t): i for i, (s, t, v) in enumerate(POOL)})
def near_swap(WA, VA_, r, e_, cj):
    """row index of the segment most similar (WeMM vector cosine) to row r among other source videos whose cosine with the sentence vector e_
    is below cj - margin -> (row, rank among other-video segments (0 = nearest), vector cosine, its sentence cosine)."""
    sim = WA @ WA[r]; sim[VA_ == VA_[r]] = -2.0; order = np.argsort(-sim)
    for k, c in enumerate(order):
        ct = float(WA[c] @ e_)
        if ct < cj - AD.margin: return int(c), k, float(sim[c]), ct
    raise RuntimeError('no near swap')
def draw_sent(rng, VD, n=None):
    n = n or rng.randint(AD.nmin, AD.nmax); tries = 0
    while True:
        tries += 1; s = rng.choice(VD['ST']); nT = len(VD['TWr'][s]); a = rng.randrange(nT - n + 1); j = rng.randrange(n); own = VD['OWN'].get((s, a + j))
        if not own: continue
        si = rng.choice(own); c = VD['TWn'][s][a:a + n] @ VD['E'][si]; mg = float(c[j] - np.delete(c, j).max())
        if mg >= AD.margin: break
    while True:
        s2, t2, v2 = rng.choice(VD['POOL'])
        if v2 != VD['VID'][(s, a + j)]: break
    sw = dict(rand=(s2, t2)); Wrand = VD['TWr'][s2][t2][None]; cj = float(c[j])
    cr, rk, vs, ct = near_swap(VD['WA'], VD['VA'], VD['ROW'][(s, a + j)], VD['E'][si], cj); s3, t3, v3 = VD['POOL'][cr]; assert v3 != VD['VID'][(s, a + j)]; sw.update(near=(s3, t3), near_rank=rk, near_vcos=round(vs, 4), near_tcos=round(ct, 4), true_tcos=round(cj, 4))
    tg = tid(VD['SE'][si]['s'])
    return dict(kind='s', W=VD['TWr'][s][a:a + n], Wsw=(VD['TWr'][s3][t3][None] if AD.swap == 'near' else Wrand), Wsw_rand=Wrand, sw_slots=[j], ids=PS + tg[:-1], tg=tg, n=n, j=j, tries=tries, margin=mg, sid=si, stream=s, a=a, swap=sw)
def vript_val(nmax_items=200, tries_per_item=8):
    I = json.load(open(f'{B}/results/r124/items.json'))['items']; Et = np.load(f'{B}/results/r124/wemm_text.npz')['E'].astype(np.float32); Et /= np.linalg.norm(Et, axis=1, keepdims=True)
    ix = {s: i for i, s in enumerate(json.load(open(f'{B}/results/r124/wemm_text_sents.json')))}; TW = {}; rng = random.Random(AD.seed9); out = []; ntry = 0; order = list(range(len(I))); rng.shuffle(order)
    VP = []
    for o in json.load(open(f'{B}/data/vript/streams.json')):
        if o['split'] != 'val' or not os.path.exists(f"{B}/results/r104/tiles/{o['stream']}.npz"): continue
        TW[o['stream']] = np.load(f"{B}/results/r104/tiles/{o['stream']}.npz")['tile'].astype(np.float32)
        for t, (ta, tb) in enumerate(o['tiles']): VP.append((o['stream'], t, next(g for g in o['segs'] if g['k0'] <= ta < g['k1'])['video']))
    WAv = np.stack([TW[s][t] / np.linalg.norm(TW[s][t]) for s, t, v in VP]); vv_ = sorted({v for _, _, v in VP}); VAv = np.array([vv_.index(v) for _, _, v in VP]); ROWv = {(s, t): i for i, (s, t, v) in enumerate(VP)}
    for q in order:
        it = I[q]; s = it['stream']; t = int(it['t'])
        if s not in TW: TW[s] = np.load(f'{B}/results/r104/tiles/{s}.npz')['tile'].astype(np.float32)
        W = TW[s]; Wn = W / np.linalg.norm(W, axis=1, keepdims=True); nT = len(W); e_ = Et[ix[it['own']['sent']]]
        for _ in range(tries_per_item):
            ntry += 1; n = rng.randint(AD.nmin, AD.nmax); a = rng.randint(max(0, t - n + 1), min(t, nT - n)); c = Wn[a:a + n] @ e_; j = t - a; mg = float(c[j] - np.delete(c, j).max())
            if mg >= AD.margin:
                while True:
                    o2 = I[rng.randrange(len(I))]
                    if o2['video'] != it['video']: break
                if o2['stream'] not in TW: TW[o2['stream']] = np.load(f"{B}/results/r104/tiles/" + o2['stream'] + ".npz")['tile'].astype(np.float32)
                Wrand = TW[o2['stream']][int(o2['t'])][None]; cr, rk, vs, ct = near_swap(WAv, VAv, ROWv[(s, t)], e_, float(c[j])); s3, t3, v3 = VP[cr]; assert v3 != VP[ROWv[(s, t)]][2]
                tg = tid(it['own']['sent']); out.append(dict(W=W[a:a + n], Wsw=(TW[s3][t3][None] if AD.swap == 'near' else Wrand), Wsw_rand=Wrand, j=j, n=n, tg=tg, margin=mg, stream=s, t=t, video=it['video'], near_rank=rk, near_vcos=vs)); break
        if len(out) >= nmax_items: break
    return out, dict(items=len(I), tried_items=order.index(q) + 1, draws=ntry, kept=len(out), streams=len({o['stream'] for o in out}), videos=len({o['video'] for o in out}), n_mean=float(np.mean([o['n'] for o in out])), pool_segments=len(VP), pool_videos=len(vv_),
                     swap=AD.swap, near_rank_mean=float(np.mean([o['near_rank'] for o in out])), near_vcos_mean=float(np.mean([o['near_vcos'] for o in out])))
# ---------------- data: VideoMarathon hard questions
def qa_data():
    TS = json.load(open(f'{B}/data/vmt/streams_train_askall.json')) + json.load(open(f'{B}/data/vmt/streams_train_extra.json')); seen = {}; STW = {}
    for si, s in enumerate(TS):
        for pc in s['pieces']:
            if pc['stem'] not in STW or pc['nseg'] > len(STW[pc['stem']]): STW[pc['stem']] = tiles(pc)
        for q in s['qs']:
            if q['fmt'] != 'mc': continue
            if q['id'] not in seen or (q.get('is_target', 1) == 1 and seen[q['id']][1].get('is_target', 1) != 1): seen[q['id']] = (si, q)
    out = []
    for i in sorted(seen):
        si, q = seen[i]; s = TS[si]; stem = q.get('stem', s['target'])
        if stem in VAL_STEMS: continue
        out.append(dict(id=i, x=QF[i], stem=stem, gt=int(QF[i]['gt']), n=len(QF[i]['options']), si=si, ev=sorted(set(int(e) for e in q['ev_segs'])), nT=int(s['nT'])))
    for st in sorted(set(STW) & VAL_STEMS): STW.pop(st)
    return TS, out, STW
WSC = {}
def wstream(TS, si):
    if si not in WSC: WSC[si] = W_of(TS[si]); assert len(WSC[si]) == TS[si]['nT']
    return WSC[si]
@torch.no_grad()
def qonly_train(items):
    fo = f'{OD}/qonly_train.json'
    if os.path.exists(fo): return json.load(open(fo))
    t0 = time.time(); QO = {it['id']: read1('val', it['x'], 0, QMP) for it in items}; reset(c0)
    json.dump(QO, open(fo + f'.{os.getpid()}', 'w')); os.replace(fo + f'.{os.getpid()}', fo); print('QONLY', len(QO), round(time.time() - t0, 1), flush=True); return QO
def draw_qa(rng, it, TS, STW, STEMS):
    W = wstream(TS, it['si']); nT = len(W); k = rng.randrange(it['n']); ev = it['ev']; e0, e1 = ev[0], ev[-1]; n = max(rng.randint(AD.nmin, min(AD.nmax, nT)), e1 - e0 + 1); a = rng.randint(max(0, e1 - n + 1), min(e0, nT - n))
    while True:
        st2 = rng.choice(STEMS)
        if st2 != it['stem']: break
    W2 = STW[st2]; s0 = rng.randrange(len(W2)); Wsw = W2[[(s0 + u) % len(W2) for u in range(len(ev))]]
    return dict(kind='q', W=W[a:a + n], Wsw=Wsw, sw_slots=[t - a for t in ev], ids=ids_of('val', it['x'], k), q=mcq(it['x'], k), nopt=it['n'], gt=(it['gt'] - k) % it['n'], n=n, id=it['id'], k=k, a=a, neg=st2)
# ---------------- batched forward of a group of samples (grad through the writes)
def sections(samples, grad=True):
    Wall, slots, ptr = [], [], []
    for S in samples: n = len(S['W']); ptr.append((len(slots), n)); Wall += [S['W'], S['Wsw']]; slots += list(range(n)) + list(S['sw_slots'])
    with torch.no_grad(): soft = proj(torch.from_numpy(np.concatenate(Wall).astype(np.float32)).to(DEV))
    Ks = {li: ([], []) for li in FULL}
    for c in range(0, len(slots), 256):
        K = writeX(soft[c:c + 256], slots[c:c + 256], True)
        for li in FULL: Ks[li][0].append(K[li][0]); Ks[li][1].append(K[li][1])
    Ks = {li: (torch.cat(Ks[li][0]), torch.cat(Ks[li][1])) for li in FULL}
    b = len(samples); Smax = max(n for _, n in ptr) * GWS; pad = torch.ones(2 * b, Smax, dtype=torch.bool, device=DEV); E = {li: [torch.zeros(2 * b, NKV, Smax, DH, dtype=Ks[li][0].dtype, device=DEV) for _ in (0, 1)] for li in FULL}
    for r, (S, (p0, n)) in enumerate(zip(samples, ptr)):
        rows = torch.arange(p0, p0 + n, device=DEV); rsw = rows.clone(); rsw[torch.tensor(S['sw_slots'], device=DEV)] = p0 + n + torch.arange(len(S['sw_slots']), device=DEV); pad[r, :n * GWS] = False; pad[b + r, :n * GWS] = False
        for li in FULL:
            for w in (0, 1): E[li][w][r, :, :n * GWS] = Ks[li][w][rows].permute(1, 0, 2, 3).reshape(NKV, n * GWS, DH); E[li][w][b + r, :, :n * GWS] = Ks[li][w][rsw].permute(1, 0, 2, 3).reshape(NKV, n * GWS, DH)
    return {li: tuple(E[li]) for li in FULL}, pad, [QMP + GWS * n for _, n in ptr]
def step_losses(SS, QS):
    """-> (loss tensors backpropagated inside, metrics)."""
    m = dict(); _m6.set_dn(DNB)
    try:
        b = len(SS); E, pad, mps = sections(SS); H = readH([S['ids'] for S in SS] * 2, mps * 2, E, pad); ls = 0.0; ce_, dl_, lg_, ok_ = [], [], [], 0
        for i, S in enumerate(SS):
            nt = len(S['tg']); ce, ll = sent_terms(H, i, nt, S['tg']); _, lls = sent_terms(H, b + i, nt, S['tg']); lg = F2.softplus(-(ll - lls)); ls = ls + ce + lg
            ce_.append(float(ce)); dl_.append(float(ll - lls)); lg_.append(float(lg)); ok_ += int(float(ll) > float(lls))
        (ls / b).backward(); del H, E
        m.update(ce_s=float(np.mean(ce_)), dll=float(np.mean(dl_)), lgt=float(np.mean(lg_)), find=ok_, tries=sum(S['tries'] for S in SS), nseg_s=sum(S['n'] for S in SS), near_rank=float(np.mean([S['swap']['near_rank'] for S in SS])), near_vcos=float(np.mean([S['swap']['near_vcos'] for S in SS])))
        b = len(QS); E, pad, mps = sections(QS); idl = [S['ids'] for S in QS]; H = readH(idl * 2, mps * 2, E, pad)
        with torch.no_grad(): Hn = readH(idl, mps)
        lq = 0.0; ce_, kl_ = [], []; c = dict(own=0, swap=0, none=0)
        for i, S in enumerate(QS):
            n, gt = S['nopt'], S['gt']; lo = F2.log_softmax(letters('val', H[i, len(idl[i]) - 1])[:n], -1); lx = F2.log_softmax(letters('val', H[b + i, len(idl[i]) - 1])[:n], -1); ln_ = F2.log_softmax(letters('val', Hn[i, len(idl[i]) - 1])[:n], -1)
            ce = -lo[gt]; kl = (ln_.exp() * (ln_ - lx)).sum(); lq = lq + ce + kl; ce_.append(float(ce)); kl_.append(float(kl)); c['own'] += int(int(lo.argmax()) == gt); c['swap'] += int(int(lx.argmax()) == gt); c['none'] += int(int(ln_.argmax()) == gt)
        (lq / b).backward(); del H, E
        m.update(ce_q=float(np.mean(ce_)), kl_q=float(np.mean(kl_)), q_own=c['own'], q_swap=c['swap'], q_none=c['none'], nseg_q=sum(S['n'] for S in QS))
    finally: _m6.set_dn('fla')
    return m
# ---------------- validation (monitor): batched no-grad writes, one read at a time
NONEV = {}
@torch.no_grad()
def validate129(step, VV, OUTD):
    t0 = time.time(); ok = 0; dl = []; ce = []
    for S in VV:
        n = S['n']; K = kv_batched(np.concatenate([S['W'], S['Wsw']]), list(range(n)) + [S['j']]); idx = torch.arange(n, device=DEV); isw = idx.clone(); isw[S['j']] = n; mp = QMP + GWS * n
        Et = {li: tuple(T[idx].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in K[li]) for li in FULL}; Es = {li: tuple(T[isw].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in K[li]) for li in FULL}
        c1, l1 = sent_ll1(mp, S['tg'], Et); c2, l2 = sent_ll1(mp, S['tg'], Es); ok += int(l1 > l2); dl.append(l1 - l2); ce.append(c1)
    t1 = time.time(); c = dict(own=0, other=0, none=0); byv = collections.defaultdict(list)
    for it in VALI: byv[it['video']].append(it)
    for t, its in byv.items():
        s = BYV[t]; W = W_of(s); Wp = W_of(BYV[s['partner']]); T = len(W); io = [min(int(u * len(Wp) / T), len(Wp) - 1) for u in range(T)]; Eo = flat(kv_batched(W, range(T))); Ex = flat(kv_batched(Wp[io], range(T))); mp = QMP + GWS * T
        for it in its:
            if it['id'] not in NONEV: NONEV[it['id']] = int(int(np.argmax(read1('val', it['x'], 0, QMP))) == it['gt'])
            c['none'] += NONEV[it['id']]; c['own'] += int(int(np.argmax(read1('val', it['x'], 0, mp, Eo, {}))) == it['gt']); c['other'] += int(int(np.argmax(read1('val', it['x'], 0, mp, Ex, {}))) == it['gt'])
    reset(c0); r = dict(step=step, find_n=len(VV), find_acc=round(ok / max(1, len(VV)), 4), find_dll=round(float(np.mean(dl)), 3) if dl else None, find_ce=round(float(np.mean(ce)), 4) if ce else None, n=len(VALI), **c, own_minus_other=c['own'] - c['other'],
                       sec_find=round(t1 - t0, 1), sec_qa=round(time.time() - t1, 1), job=JOB, gpu=GPU)
    print('VAL', json.dumps(r), flush=True)
    if OUTD: open(f'{OUTD}/val.jsonl', 'a').write(json.dumps(r) + '\n')
    return r
def gnorm9(ps): return float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in ps if p.grad is not None) + 0.0)) if any(p.grad is not None for p in ps) else 0.0
def train129(nsteps, OUTD, smoke=False):
    os.makedirs(OUTD, exist_ok=True); VD = vript_data(); TS, QI, STW = qa_data(); QO = qonly_train(QI); HARD = [it for it in QI if int(np.argmax(QO[it['id']])) != it['gt']]; STEMS = sorted(STW)
    VV, vinfo = vript_val(); info = dict(vript_streams=len(VD['ST']), vript_segments=len(VD['POOL']), vript_videos=len({v for _, _, v in VD['POOL']}), qa_questions=len(QI), qa_qonly_right=len(QI) - len(HARD), qa_hard=len(HARD), qa_hard_videos=len({it['stem'] for it in HARD}),
                                 qa_hard_nev=dict(sorted(collections.Counter(len(it['ev']) for it in HARD).items())), neg_pool_videos=len(STW), vript_val=vinfo, prompt_sentence='\n' + INSTR_S + post_q, prompt_tokens=len(PS), dn=DNB, hyper=dict(steps=AD.steps, bs_s=AD.bs_s, bs_q=AD.bs_q, nmin=AD.nmin, nmax=AD.nmax, margin=AD.margin, lr=AD.lr9, weight_decay=0.01, warmup=10, clip=1.0, seed=AD.seed9, lora_A_seed=110, val_every=AD.val_every, max_write_rows_per_forward=256))
    print('DATA', json.dumps(info), 'gpu', GPU, flush=True)
    if not smoke: json.dump(info, open(f'{OD}/data_info.json', 'w'), ensure_ascii=False)
    lora_reinit(); LP = LZ.params(); LA = [m.A for m in LZ.LORA['mods'].values()]; LB = [m.B for m in LZ.LORA['mods'].values()]
    opt = torch.optim.AdamW([dict(params=LP, lr=AD.lr9, weight_decay=0.01)]); cosf = lambda s: 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, AD.steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, [lambda s: min(1.0, (s + 1) / 10) * cosf(s)]); order = make_order(len(HARD), AD.steps, AD.bs_q, AD.seed9); SP = f'{OUTD}/state.pt'; start = 0
    def ck(step): return dict(arm='L129', step=step, lora=LZ.state(), VIS_RMS=float(proj.scale), projector='results/r125/B2/final.pt')
    if os.path.exists(SP) and not smoke:
        st = torch.load(SP, map_location='cpu', weights_only=False); LZ.load(st['lora']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); start = st['step']; print('RESUMED at step', start, flush=True)
    if start == 0 and not smoke: validate129(0, VV, OUTD); torch.save(ck(0), f'{OUTD}/val_step0.pt')
    acc = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    for step in range(start, nsteps):
        t1 = time.time(); rng = random.Random(AD.seed9 * 1000003 + step); SS = [draw_sent(rng, VD) for _ in range(AD.bs_s)]; QS = [draw_qa(rng, HARD[order[step * AD.bs_q + b]], TS, STW, STEMS) for b in range(AD.bs_q)]
        m = step_losses(SS, QS); g = dict(gA=gnorm9(LA), gB=gnorm9(LB)); torch.nn.utils.clip_grad_norm_(LP, 1.0); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        r = dict(step=step + 1, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in m.items()}, **{k: round(v, 4) for k, v in g.items()}, lr=round(sched.get_last_lr()[0], 7), sec=round(time.time() - t1, 2), job=JOB, gpu=GPU); acc.append(r)
        if not smoke: open(f'{OUTD}/log.jsonl', 'a').write(json.dumps(r) + '\n')
        if smoke or (step + 1) % 50 == 0:
            w = acc[-50:]; print('STEP', json.dumps(dict(step=step + 1, ce_s=round(np.mean([x['ce_s'] for x in w]), 4), dll=round(np.mean([x['dll'] for x in w]), 3), find=round(sum(x['find'] for x in w) / (len(w) * AD.bs_s), 3), kept=round(len(w) * AD.bs_s / sum(x['tries'] for x in w), 4),
                  ce_q=round(np.mean([x['ce_q'] for x in w]), 4), kl_q=round(np.mean([x['kl_q'] for x in w]), 5), q_own=round(sum(x['q_own'] for x in w) / (len(w) * AD.bs_q), 3), q_swap=round(sum(x['q_swap'] for x in w) / (len(w) * AD.bs_q), 3), q_none=round(sum(x['q_none'] for x in w) / (len(w) * AD.bs_q), 3),
                  gA=r['gA'], gB=r['gB'], lr=r['lr'], sec_step=round(np.mean([x['sec'] for x in w]), 2), el=round(time.time() - t0), gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))), flush=True)
        if (step + 1) % AD.val_every == 0 and not smoke:
            validate129(step + 1, VV, OUTD); torch.save(ck(step + 1), f'{OUTD}/val_step{step + 1}.pt'); torch.save(dict(ck(step + 1), opt=opt.state_dict(), sched=sched.state_dict()), SP + '.tmp'); os.replace(SP + '.tmp', SP)
    return dict(VD=VD, TS=TS, HARD=HARD, STW=STW, STEMS=STEMS, VV=VV, info=info, ck=ck)
# ---------------- evaluation (one read at a time)
def probe_read(S_, x, mp, E, G):
    nb = E[FULL[0]][0].shape[2]; R29['probe'] = {}; R29['nb'] = nb; read1(S_, x, 0, mp, E, {}); pr = R29['probe']; R29['probe'] = None
    return dict(gm=[[round(float(v), 5) for v in pr[li].view(nb // GWS, GWS).sum(1)] for li in FULL])
def load_lora(path):
    lora_reinit(); st = torch.load(f'{B}/{path}', map_location='cpu', weights_only=False); nt = LZ.load(st['lora']); assert nt == 24, nt
    for p in LZ.params(): p.requires_grad_(False)
    return st.get('step')
def write_rows(fo, rows, meta):
    with open(fo + '.tmp', 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
        f.write(json.dumps(dict(kind='meta', **meta)) + '\n')
    os.replace(fo + '.tmp', fo)
@torch.no_grad()
def eval129():
    LO = [kv.split('=') for kv in AD.loras.split(',')]; SETS9 = AD.sets9.split(','); NONEC = {}; LV = LVBI[:AD.limit] if AD.limit else LVBI; VA = VALI[:AD.limit] if AD.limit else VALI   # --limit: code-path test only
    if 'fv' in SETS9 and AD.part == 0:
        # sentence finding on the Vript validation streams, by window size, near and random swap, LoRA = 0 and every LoRA (lead 2026-11-16);
        # a larger fixed draw than the training monitor's (every one of the 600 items gets up to 24 window draws); one read at a time
        VV2, vi2 = vript_val(600, 24); VV2 = VV2[:AD.limit] if AD.limit else VV2
        for name, path in [('zero', None)] + LO:
            fo = f'{OD}/eval/{name}_fv.jsonl'
            if os.path.exists(fo): continue
            if path: step = load_lora(path)
            else: lora_reinit(); step = 0
            t0 = time.time(); out = []
            for q, S in enumerate(VV2):
                n = S['n']; K = kv_batched(np.concatenate([S['W'], S['Wsw'], S['Wsw_rand']]), list(range(n)) + [S['j'], S['j']]); mp = QMP + GWS * n; ll = {}
                for key, src in (('true', None), ('near', n), ('rand', n + 1)):
                    ix = torch.arange(n, device=DEV)
                    if src is not None: ix[S['j']] = src
                    ll[key] = round(sent_ll1(mp, S['tg'], {li: tuple(T[ix].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in K[li]) for li in FULL})[1], 4)
                out.append(dict(kind='q', id=q, n=n, j=S['j'], stream=S['stream'], t=S['t'], video=S['video'], ntok=len(S['tg']), margin=round(S['margin'], 4), near_rank=S['near_rank'], near_vcos=round(S['near_vcos'], 4), ll=ll))
            write_rows(fo, out, dict(lora=name, path=path, lora_step=step, set='fv', n=len(out), sec=round(time.time() - t0, 1), gpu=GPU, job=JOB, node=NODE, val=vi2)); print('EVAL fv', name, len(out), round(time.time() - t0, 1), flush=True)
    for name, path in LO:
        step = load_lora(path); meta = dict(lora=name, path=path, lora_step=step, gpu=GPU, job=JOB, node=NODE, part=AD.part, nparts=AD.nparts); print('LORA', json.dumps(meta), flush=True)
        if 'ev' in SETS9 and AD.part == 0:
            for S_, items in (('lvb', LV), ('val', VA)):
                fo = f'{OD}/eval/{name}_ev_{S_}.jsonl'
                if os.path.exists(fo): continue
                t0 = time.time(); out = []
                for it in items:
                    key = (S_, it['id']); LG = eval_single(it, proj, allk=True, none=key not in NONEC)
                    if key not in NONEC: NONEC[key] = {k: v for k, v in LG.items() if k.startswith('none')}
                    else: LG.update(NONEC[key])
                    out.append(qrow(it, LG))
                write_rows(fo, out, dict(meta, set=S_, n=len(out), sec=round(time.time() - t0, 1))); print('EVAL ev', name, S_, len(out), round(time.time() - t0, 1), flush=True)
        if 'ms' in SETS9:
            if AD.part == 0:
                fo = f'{OD}/eval/{name}_ms_val.jsonl'
                if not os.path.exists(fo):
                    t0 = time.time(); out = []; byv = collections.defaultdict(list)
                    for it in VA: byv[it['video']].append(it)
                    for t, its in byv.items():
                        s = BYV[t]; W = W_of(s); Wp = W_of(BYV[s['partner']]); T = len(W); io = [min(int(u * len(Wp) / T), len(Wp) - 1) for u in range(T)]; Eo = flat(kv_single(W, range(T))); Ex = flat(kv_single(Wp[io], range(T))); mp = QMP + GWS * T
                        for it in its:
                            x = it['x']; n = it['n_opt']; LG = {}; ev = sorted(set(int(a) for a in it['segs']))
                            for k in range(n):
                                key = ('val', it['id'], k)
                                if key not in NONEC: NONEC[key] = (read1('val', x, k, QMP), read1('val', x, k, mp))
                                LG[f'none@o{k}'], LG[f'nsh@o{k}'] = NONEC[key]; LG[f'own@o{k}'] = read1('val', x, k, mp, Eo, {}); LG[f'other@o{k}'] = read1('val', x, k, mp, Ex, {})
                            out.append(dict(kind='q', set='val', id=it['id'], video=t, stem=it.get('stem', t), is_target=int(it.get('is_target', 1)), gt=int(it['gt']), n_opt=int(n), T=int(T), ev_segs=ev, lg=LG, att=dict(U=probe_read('val', x, mp, Eo, None))))
                    write_rows(fo, out, dict(meta, set='ms_val', n=len(out), sec=round(time.time() - t0, 1))); print('EVAL ms val', name, len(out), round(time.time() - t0, 1), flush=True)
            vids = [v for i, v in enumerate(VALL) if i % AD.nparts == AD.part]; vids = vids[:1] if AD.limit else vids
            for v in vids:
                fo = f'{OD}/eval/{name}_ms_lvb_{v}.jsonl'
                if os.path.exists(fo): continue
                t0 = time.time(); z = np.load(f'{TL}/{v}.npz'); sp = np.array(z['tiles'], float); W = z['tile'].astype(np.float32); T = len(W); u = VALL[(VALL.index(v) + 1) % len(VALL)]; Wu = np.load(f'{TL}/{u}.npz')['tile'].astype(np.float32)
                io = [min(int(t * len(Wu) / T), len(Wu) - 1) for t in range(T)]; KO = kv_single(W, range(T)); KX = kv_single(Wu[io], range(T)); G = groups_for(T); tw = time.time() - t0; NU = min(51, T)
                secs = dict(M=(merged(KO, G), merged(KX, G), QMP + GWS * T), U=(flat(KO, NU), flat(KX, NU), QMP + GWS * NU)); out = []
                for it in [i_ for i_ in LV if i_['video'] == v]:
                    x = it['x']; ea, eb = float(x['ev_a']), float(x['ev_b']); hit = np.where((sp[:, 0] <= eb) & (sp[:, 1] > ea))[0]; ev = [int(np.argmin(np.abs(sp.mean(1) - (ea + eb) / 2)))] if len(hit) == 0 else [int(a) for a in hit]
                    evg = [g for g, mem in enumerate(G) if set(mem) & set(ev)]; in51 = bool(eb <= 1530.0 and max(ev) < NU); LG = {}; att = {}
                    for k in range(4):
                        key = ('lvb', it['id'], k)
                        if key not in NONEC: NONEC[key] = (read1('lvb', x, k, QMP), read1('lvb', x, k, secs['M'][2]), read1('lvb', x, k, secs['U'][2]))
                        LG[f'none@o{k}'], LG[f'nshM@o{k}'], LG[f'nshU@o{k}'] = NONEC[key]
                        for lay in ('M', 'U'):
                            if lay == 'U' and not in51: continue
                            LG[f'{lay}:own@o{k}'] = read1('lvb', x, k, secs[lay][2], secs[lay][0], {}); LG[f'{lay}:other@o{k}'] = read1('lvb', x, k, secs[lay][2], secs[lay][1], {})
                    att['M'] = probe_read('lvb', x, secs['M'][2], secs['M'][0], G)
                    if in51: att['U'] = probe_read('lvb', x, secs['U'][2], secs['U'][0], None)
                    out.append(dict(kind='q', set='lvb', id=it['id'], video=v, other=u, task=it['task'], gt=int(it['gt']), n_opt=4, T=int(T), n_groups=len(G), ev_segs=ev, ev_groups=evg, ev_b=eb, in51=in51, lg=LG, att=att))
                write_rows(fo, out, dict(meta, set='ms_lvb', video=v, T=int(T), groups=len(G), n=len(out), sec=round(time.time() - t0, 1), sec_writes=round(tw, 1))); print('EVAL ms lvb', name, v, len(out), 'T', T, round(time.time() - t0, 1), flush=True)
                del KO, KX, secs; torch.cuda.empty_cache()
    reset(c0)
if AD.mode == 'swap0':
    # LoRA = 0 (B = 0): share of sentence samples with LL_true > LL_swap under the near swap and, on the same samples, under the random swap
    lora_reinit(); VD = vript_data(); VV, vinfo = vript_val(); rng = random.Random(AD.seed9 * 7 + 1); SS = [draw_sent(rng, VD) for _ in range(200)]; R0 = dict(gpu=GPU, job=JOB, loraB_absmax=max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values()), vript_val=vinfo)
    def acc(samples, key):
        ok = 0; dl = []
        with torch.no_grad():
            for c in range(0, len(samples), 8):
                ch = [dict(S, Wsw=S[key]) for S in samples[c:c + 8]]; E, pad, mps = sections(ch); H = readH([S['ids'] for S in ch] * 2, mps * 2, E, pad)
                for i, S in enumerate(ch): l1 = float(sent_terms(H, i, len(S['tg']), S['tg'])[1]); l2 = float(sent_terms(H, len(ch) + i, len(S['tg']), S['tg'])[1]); ok += int(l1 > l2); dl.append(l1 - l2)
        return dict(n=len(samples), true_gt_swap=round(ok / len(samples), 4), dll_mean=round(float(np.mean(dl)), 3), dll_median=round(float(np.median(dl)), 3))
    for S in VV: S['ids'] = PS + S['tg'][:-1]; S['sw_slots'] = [S['j']]
    for S in SS: S['Wnear'] = VD['TWr'][S['swap']['near'][0]][S['swap']['near'][1]][None]
    for S in VV: S['Wnear'] = S['Wsw'] if AD.swap == 'near' else None
    R0['train_draws_near'] = acc(SS, 'Wnear'); R0['train_draws_random'] = acc(SS, 'Wsw_rand'); R0['val_set_near'] = acc(VV, 'Wsw'); R0['val_set_random'] = acc(VV, 'Wsw_rand')
    R0['near_rank_mean'] = float(np.mean([S['swap']['near_rank'] for S in SS])); R0['near_rank_0_share'] = float(np.mean([S['swap']['near_rank'] == 0 for S in SS])); R0['near_vcos_mean'] = float(np.mean([S['swap']['near_vcos'] for S in SS]))
    R0['true_tcos_mean'] = float(np.mean([S['swap']['true_tcos'] for S in SS])); R0['near_tcos_mean'] = float(np.mean([S['swap']['near_tcos'] for S in SS])); R0['kept_share'] = round(len(SS) / sum(S['tries'] for S in SS), 4)
    by = {}
    with torch.no_grad():
        for lo, hi in ((5, 20), (21, 35), (36, 51)): sub_ = [S for S in SS if lo <= S['n'] <= hi]; by[f'{lo}-{hi}'] = acc(sub_, 'Wnear') if sub_ else None
    R0['train_draws_near_by_n'] = by; json.dump(R0, open(f'{OD}/swap0.json', 'w'), indent=1); print('SWAP0', json.dumps(R0), flush=True)
elif AD.mode == 'qonly':
    TS, QI, STW = qa_data(); QO = qonly_train(QI); print('HARD', sum(int(np.argmax(QO[it['id']])) != it['gt'] for it in QI), 'of', len(QI), flush=True)
elif AD.mode == 'train':
    ctx = train129(AD.steps, f'{OD}/L'); torch.save(ctx['ck'](AD.steps), f'{OD}/L/final.pt')
    ref = load_proj100(PB2).eval(); CH = dict(job=JOB, node=NODE, gpu=GPU, projector_maxdiff_after_training_vs_b2_file=float(max((a.detach().float() - b.detach().float()).abs().max() for a, b in zip(proj.parameters(), ref.parameters()))), loraB_absmax=max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values()))
    json.dump(CH, open(f'{OD}/checks_train.json', 'w'), indent=1); print('TRAIN_DONE129', json.dumps(CH), flush=True)
elif AD.mode == 'eval': eval129(); print('EVAL_DONE129', flush=True)
elif AD.mode == 'smoke':
    CH = dict(gpu=GPU, job=JOB, dn=DNB); t0 = time.time(); AD.steps = max(AD.steps, 2000); ctx = train129(AD.smoke_n, f'{OD}/smoke', smoke=True); CH['data'] = ctx['info']; CH['sec_data_and_updates'] = round(time.time() - t0, 1)
    CH['loraB_absmax_after_updates'] = max(float(m.B.abs().max()) for m in LZ.LORA['mods'].values())
    # (1) batched training read (padding, explicit attention) vs the one-at-a-time reference read, same weights, no grad
    rng = random.Random(7); SS = [draw_sent(rng, ctx['VD'], n) for n in (5, 17, 33, 51)]; QS = [draw_qa(rng, ctx['HARD'][i], ctx['TS'], ctx['STW'], ctx['STEMS']) for i in (0, 50, 100, 150)]
    with torch.no_grad():
        E, pad, mps = sections(SS); H = readH([S['ids'] for S in SS] * 2, mps * 2, E, pad); d = []; fl = 0
        for i, S in enumerate(SS):
            n = S['n']; K = kv_single(np.concatenate([S['W'], S['Wsw']]), list(range(n)) + [S['j']]); idx = torch.arange(n, device=DEV); isw = idx.clone(); isw[S['j']] = n
            for h, ix in ((0, idx), (1, isw)):
                Er = {li: tuple(T[ix].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in K[li]) for li in FULL}; ref = sent_ll1(QMP + GWS * n, S['tg'], Er)[1]; mine = float(sent_terms(H, h * len(SS) + i, len(S['tg']), S['tg'])[1]); d.append(abs(ref - mine) / len(S['tg']))
        CH['sentence_LL_batched_vs_single_per_token_absdiff'] = dict(max=round(max(d), 4), mean=round(float(np.mean(d)), 4), n=len(d))
        E, pad, mps = sections(QS); idl = [S['ids'] for S in QS]; H = readH(idl * 2, mps * 2, E, pad); d = []
        for i, S in enumerate(QS):
            n = S['n']; K = kv_single(np.concatenate([S['W'], S['Wsw']]), list(range(n)) + list(S['sw_slots'])); idx = torch.arange(n, device=DEV); isw = idx.clone(); isw[torch.tensor(S['sw_slots'], device=DEV)] = n + torch.arange(len(S['sw_slots']), device=DEV)
            for h, ix in ((0, idx), (1, isw)):
                Er = {li: tuple(T[ix].permute(1, 0, 2, 3).reshape(1, NKV, -1, DH) for T in K[li]) for li in FULL}; reset(c0); ref = qa_read(c0, QMP + GWS * n, S['q'], Er, {})[1].float().cpu(); mine = letters('val', H[h * len(QS) + i, len(idl[i]) - 1])[:S['nopt']].float().cpu()
                d.append(float((ref - mine).abs().max())); fl += int(ref.argmax() != mine.argmax())
        reset(c0); CH['qa_letters_batched_vs_single'] = dict(max_diff=round(max(d), 4), choice_differs=fl, reads=len(d))
        # (2) swapped section differs from the true one only at the swapped slots
        S = SS[1]; E, pad, mps = sections([S]); dk = (E[FULL[0]][0][0].float() - E[FULL[0]][0][1].float()).abs().sum((0, 2)).view(-1, GWS).sum(1); CH['swap_slots_changed'] = [int(i) for i in torch.nonzero(dk > 0).flatten()]; CH['swap_slot_expected'] = S['sw_slots']
    # (3) validation monitor and evaluation timings on small pieces
    t1 = time.time(); r = validate129(AD.smoke_n, ctx['VV'][:20], None); CH['val_monitor'] = r; CH['sec_val_20sent_209q'] = round(time.time() - t1, 1)
    torch.save(ctx['ck'](AD.smoke_n), f'{OD}/smoke/final.pt'); CH['gb_peak'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    json.dump(CH, open(f'{OD}/smoke_checks.json', 'w'), indent=1, ensure_ascii=False); print('SMOKE129', json.dumps(CH, ensure_ascii=False), flush=True)
print('ALL_DONE129', flush=True)
