"""ovo-106 shared code: VideoMarathon QA on whole Vript videos, read exactly as LVBench evaluation (question at the stream end; prompt prefix +
B1 detail store + recent window + all segment groups; nothing masked). One pass per video: the B1 stream with the carved segment budget runs once,
a real CPU copy of the full cache (full-attention KV + all DeltaNet/conv states) is kept at every segment end; every write is redone from these
snapshots (each write sees only its own snapshot; writes are cut out right away, as in evaluation).
Multiple choice prompt = LVBench: '\\n' + question + '\\n' + 'A. ...' lines + "\\nAnswer with the option's letter from the given choices directly." +
chat-template assistant start; target = the correct letter (1 token). Open question: '\\n' + question + '\\nAnswer the question in one or two
sentences.' + assistant start; target = answer text + <|im_end|>. Loss per question = mean cross-entropy over its own answer tokens."""
from m104one import *
QA = json.load(open(f'{B}/data/vmarathon/qa77.json')); TD6 = f'{B}/results/r106/tiles'
LETT = [proc.tokenizer.encode(L, add_special_tokens=False)[0] for L in 'ABCDE']
INSTR_MC = "\nAnswer with the option's letter from the given choices directly."; INSTR_OE = '\nAnswer the question in one or two sentences.'
def prompt_ids(q):
    if q['fmt'] == 'mc':
        t = '\n' + q['question'] + '\n' + '\n'.join(f'{"ABCDE"[i]}. {o}' for i, o in enumerate(q['options'])) + INSTR_MC + post_q
        return proc.tokenizer.encode(t, add_special_tokens=False), [LETT[q['gt']]]
    return proc.tokenizer.encode('\n' + q['question'] + INSTR_OE + post_q, add_special_tokens=False), proc.tokenizer.encode(q['answer'], add_special_tokens=False)[:96] + [EOS]
def qa_read(cache, mp, q, E=None, BZ=None):
    """-> (ce, letter scores or None); ce = mean token cross-entropy over the answer tokens (one value per question)."""
    p, t = prompt_ids(q); ids = torch.tensor(p + t[:-1], device=DEV); h = qpass_seq(cache, mp, ids, E, BZ)
    lg = model.lm_head(h[len(p) - 1:]).float(); ce = Fn.cross_entropy(lg, torch.tensor(t, device=DEV))
    sc = None
    if q['fmt'] == 'mc':
        g = lg[0]; sc = torch.stack([torch.logsumexp(g[LET5[i]], -1) for i in range(len(q['options']))])
    return ce, sc
def decode_video(x):
    return decode_vript(dict(nC=x['nC'], segs=[dict(video=x['vid'], la=0, lb=x['nC'])]))
@torch.no_grad()
def stream_full(x, pairs, seed, hook_extra=None):
    """one B1 stream over the whole video with the segment budget carved; snapshots at every segment end; full (unmasked) end cache."""
    Bc = build_inp_pairs(pairs); S = build_gpu(Bc); S['ks'] = Bc['ks']; nC = len(S['spans']); P = S['P']; mp = maxpos(S, nC - 1)
    t0 = time.time(); VCc = vision_all(S); tv = time.time() - t0
    z = np.load(f"{TD6}/{x['vid']}.npz"); kends = [int(k) for k in z['kend']]; nT = len(kends); SIDE_AT = {}
    for t, ke in enumerate(kends): SIDE_AT.setdefault(ke, []).append(t)
    SNAP, TPOS = {}, {}
    def hook(k, cache):
        if k not in SIDE_AT: return
        sn = dict(kv={li: (cache.layers[li].keys.to('cpu', copy=True), cache.layers[li].values.to('cpu', copy=True)) for li in FULL},
                  lin={i: (r.to('cpu', copy=True), cv.to('cpu', copy=True)) for i, (r, cv) in lin_states(cache).items()})
        for t in SIDE_AT[k]: SNAP[t] = sn; TPOS[t] = maxpos(S, k) + 1
        if hook_extra is not None: hook_extra(k, cache, SIDE_AT[k])
    nsched = [min(MBUD, S['spans'][k][1]) for k in range(nC)]; nsec = nsec_schedule(kends, nC, GWS, GMAX * GWS)
    c0 = fwd(S, 0, P, None); C0 = dict(kv={li: (c0.layers[li].keys.clone(), c0.layers[li].values.clone()) for li in FULL}, lin={i: (r.clone(), cv.clone()) for i, (r, cv) in lin_states(c0).items()}); del c0
    t0 = time.time(); cache, lay, st = stream100(S, seed, VCc, nsched, nsec, hook=hook); ts = time.time() - t0; del VCc
    return dict(S=S, P=P, mp=mp, cache=cache, lay=lay, SNAP=SNAP, TPOS=TPOS, nT=nT, C0=C0, W=torch.from_numpy(z['tile'].astype(np.float32)).to(DEV),
                info=dict(sec_vision=round(tv, 1), sec_stream=round(ts, 1), nsnap=len({id(v) for v in SNAP.values()}), budget=st['over_base_max']))
def tmpl_cache():
    """a cache object of the right structure; every full-attention KV and DeltaNet/conv state is replaced from a snapshot before use."""
    with torch.no_grad(): return lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
def load_snap(tm, sn):
    set_kv(tm, {li: (sn['kv'][li][0].to(DEV), sn['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in sn['lin'].items()})
def write_one(tm, R1, t, s_t):
    load_snap(tm, R1['SNAP'][t]); N0 = {li: tm.layers[li].keys.shape[2] for li in FULL}; p = (R1['TPOS'][t] + torch.arange(GWS, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    lm(inputs_embeds=torch.cat([EV[:1], s_t, EV[1:]])[None], position_ids=p, past_key_values=tm, use_cache=True)
    return {li: (tm.layers[li].keys[:, :, N0[li]:], tm.layers[li].values[:, :, N0[li]:]) for li in FULL}
@torch.no_grad()
def section_of(R1, soft):
    """no-grad writes of all segments from their snapshots (time order) -> per-segment KV {li: (nT, NKV, 10, d)} and the groups."""
    tm = tmpl_cache(); K_ = {li: [] for li in FULL}; V_ = {li: [] for li in FULL}
    for t in range(R1['nT']):
        o = write_one(tm, R1, t, soft[t])
        for li in FULL: K_[li].append(o[li][0].clone()); V_[li].append(o[li][1].clone())
    return {li: torch.cat(K_[li]) for li in FULL}, {li: torch.cat(V_[li]) for li in FULL}, groups_for(R1['nT'])
def recompute_writes(R1, sl, RK, RV):
    """exact gradient of the writes: each segment's write redone with grad from its snapshot, segment-KV grads pushed into the soft tokens sl."""
    tm = tmpl_cache()
    for t in range(R1['nT']):
        o = write_one(tm, R1, t, sl[t]); outs, grads = [], []
        for li in FULL: outs += [o[li][0], o[li][1]]; grads += [RK[li].grad[t:t + 1], RV[li].grad[t:t + 1]]
        torch.autograd.backward(outs, grads)
def save_valcache(R1, path):
    cache = R1['cache']
    d = dict(SNAP=R1['SNAP'], TPOS=R1['TPOS'], nT=R1['nT'], mp=R1['mp'], P=R1['P'], lay=R1['lay'], C0=R1['C0'],
             END=dict(kv={li: (cache.layers[li].keys.cpu(), cache.layers[li].values.cpu()) for li in FULL}, lin={i: (r.cpu(), cv.cpu()) for i, (r, cv) in lin_states(cache).items()}))
    torch.save(d, path + '.tmp'); os.replace(path + '.tmp', path)
def load_valcache(path, x):
    d = torch.load(path, map_location='cpu', weights_only=False)
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (d['END']['kv'][li][0].to(DEV), d['END']['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in d['END']['lin'].items()})
    z = np.load(f"{TD6}/{x['vid']}.npz")
    return dict(S=None, P=d['P'], mp=d['mp'], cache=tm, lay=d['lay'], SNAP=d['SNAP'], TPOS=d['TPOS'], nT=d['nT'], C0=d['C0'], W=torch.from_numpy(z['tile'].astype(np.float32)).to(DEV))
def cache_from(state):
    with torch.no_grad(): tm = lm(input_ids=pq[None], position_ids=torch.arange(len(pq), device=DEV).view(1, 1, -1).expand(3, 1, -1), use_cache=True).past_key_values
    set_kv(tm, {li: (state['kv'][li][0].to(DEV), state['kv'][li][1].to(DEV)) for li in FULL}); set_lin(tm, {i: (r.to(DEV), cv.to(DEV)) for i, (r, cv) in state['lin'].items()}); return tm

# ---- DeltaNet backend switch (H100: the fla/Triton backward kernels fail there; the torch reference implementation is used for passes with grad)
from transformers.models.qwen3_5 import modeling_qwen3_5 as _mq
_GDNS = [l.linear_attn for l in lm.layers if hasattr(l, 'linear_attn')]
_FLA = [(m_.chunk_gated_delta_rule, m_.recurrent_gated_delta_rule, m_.norm) for m_ in _GDNS]
_TOR = []
for m_ in _GDNS:
    n_ = _mq.Qwen3_5RMSNormGated(m_.head_v_dim, eps=m_.layer_norm_epsilon).to(device=m_.norm.weight.device, dtype=m_.norm.weight.dtype)
    with torch.no_grad(): n_.weight.copy_(m_.norm.weight)
    n_.requires_grad_(False); _TOR.append((_mq.torch_chunk_gated_delta_rule, _mq.torch_recurrent_gated_delta_rule, n_))
DN = {'now': 'fla'}
def set_dn(b):
    for m_, (c_, r_, n_) in zip(_GDNS, _FLA if b == 'fla' else _TOR): m_.chunk_gated_delta_rule, m_.recurrent_gated_delta_rule, m_.norm = c_, r_, n_
    DN['now'] = b
