"""Card 2: per-video reader LoRA trained at test time with a provenance target ("which segment does this description come from").
Hypothesis: after the stream and before any question, training a query-only LoRA so that the model's own 16 s description of segment k
puts ~15% of its attention on the store entries of segment k teaches a video-specific way of reading the store; on real LVBench questions
the attention share on evidence entries then rises (store baseline ~2.2%) and accuracy rises, and a LoRA trained on another video does not help.
Setup = lvb_boost.py (ms-61): results/ucache window cache + carried DeltaNet state; grouped store (top 4096 representatives, read as count copies).
LoRA: rank 8 on q_proj of the 8 full-attention layers, applied to the query half of q_proj only (gate half untouched), so only "where to look"
changes; cached store/window K/V are unaffected. Gradients are local per layer: the input to each full-attention block and its output are
detached during training, so the loss at layer l only reaches the LoRA of layer l (no backward through DeltaNet layers or across layers).
Training text per segment: '\nQuestion: Which part of the video shows this? <description>' + answer suffix + post (same template as real questions),
positions after the video, context = [store + window]. Loss per full layer: mean over the description positions (after the fixed question prefix)
of max(0, log TAU - log m), m = head-mean attention share on the store copies of segment k; plus LAM x preservation term = KL(base || LoRA) of the
attention distribution over all keys except the segment-k copies (renormalised), mean over all text positions and heads; the base distribution
comes from a no-LoRA pass on the same text. The term keeps the rest of the reading pattern unchanged while share moves onto segment k
(an output-logit KL would need backward through all layers, which the local-gradient design avoids). The reference has no LoRA in any layer,
so the term also counts upstream LoRA effects that layer l cannot undo. Mean over layers. Segments: those with entries in the grouped store; up to 64 for training
(EPOCHS passes, AdamW lr LR, clip 1.0), up to 16 held out (attention share only). Shuffled-provenance LoRA: same descriptions, targets permuted
to other segments (derangement). Other-video LoRA: own LoRA of the next video in this part (cyclic).
Answer pass conditions (grouped store, SDPA path as ms-61; flash reference as check): store; store + own LoRA; store + shuffled-provenance LoRA;
store + other-video LoRA. Logged per condition: evidence share of the last query (head mean, layer mean), as lvb_boost.
Pre-registered (1114 q, video bootstrap): own - store >= +0.015 with CI excluding 0; own - other-video >= +0.02; own LoRA evidence share >= 5%;
other-video - store >= -0.01; own - shuffled-provenance >= +0.015 (else the gain is not from the provenance signal). Fail if the first or second does not hold.
Variant (ms-65, after ms-64 showed the LoRA learned "look at the store more" instead of "look at the right segment"):
LOSS=instore uses the share of segment k inside the store only (target / all store copies), hinge at TAUIN, so raising total store attention
earns nothing; TEXT=selfqa trains on the existing self-written multiple-choice questions of segment k (results/lvb_selfqa, 2 per segment,
'Question: ' prefix removed to match real questions; only provenance is used, never the answer letter). Defaults (desc, total) = ms-64.
Output: {OUTD}/p{PART}_{TAG}.jsonl (question rows + video rows), LoRAs and training logs in {OUTD}/lora/. Analysis keeps only videos with a video
row and drops duplicate uids (a preempted write can leave partial rows)."""
import os, sys, json, math, time, zlib, re
sys.argv = ['x', '--out', 'results/lvb_card2/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
OUTD = os.environ.get('OUTD', 'results/lvb_card2'); os.makedirs(f'{OUTD}/lora', exist_ok=True)
PART, NP = int(os.environ.get('PART', '0')), int(os.environ.get('NPARTS', '1'))
ONLY = [v for v in os.environ.get('VIDEOS', '').split(':') if v]
MAXQ = int(os.environ.get('MAXQ', '0')); LR = float(os.environ.get('LR', '1e-4')); TAU = float(os.environ.get('TAU', '0.15'))
EPOCHS = int(os.environ.get('EPOCHS', '2')); RANK = 8; NTRAIN, NHELD = int(os.environ.get('NTRAIN', '64')), 16; LAM = float(os.environ.get('LAM', '0.1'))
LOSS = os.environ.get('LOSS', 'total'); TEXT = os.environ.get('TEXT', 'desc'); TAUIN = float(os.environ.get('TAUIN', '0.3')); assert LOSS in ('total', 'instore') and TEXT in ('desc', 'selfqa')
TAG = f'lr{LR:g}_tau{TAU:g}_ep{EPOCHS}_nt{NTRAIN}_r{RANK}_lam{LAM:g}' + ('' if (LOSS, TEXT) == ('total', 'desc') else f'_{LOSS}{TAUIN:g}_{TEXT}') + (f'_q{MAXQ}' if MAXQ else ''); OUT = f'{OUTD}/p{PART}_{TAG}.jsonl'
PREFIX = 'Question: Which part of the video shows this? '
T0 = len(proc.tokenizer.encode('\n' + PREFIX.rstrip(), add_special_tokens=False)) if TEXT == 'desc' else 1   # positions before T0 are identical for every segment
SUFFIX = "\nAnswer with the option's letter from the given choices directly."
B = {'on': False, 'train': False, 'ref_mode': False, 'ref': {}, 'tgt': None, 'loss': [], 'kl': [], 'mtr': [], 'mtot': [], 'calls': 0, 'masks': None, 'mass': None, 'shape_log': []}
_o = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def causal(nq, nk, query):
    i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
    return torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > (nk - nq) + i, float('-inf'))
def attn(module, query, key, value, attention_mask, **kw):
    if B['on'] and module.layer_idx in FULL:
        nq, nk = query.shape[2], key.shape[2]; m = causal(nq, nk, query); sc_ = kw.get('scaling', getattr(module, 'scaling', None)); B['calls'] += 1
        if len(B['shape_log']) < 2: B['shape_log'].append([nq, nk, list(query.shape), list(key.shape)])
        Kr = None
        if B['train']:   # provenance loss on this layer; output computed from the detached query
            Kr = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
            s_ = (query.float() @ Kr.transpose(-1, -2)) * sc_ + m.float().clamp(min=-1e30)   # (1, H, nq, nk); finite mask keeps the KL NaN-free
            tg = B['tgt'].to(query.device); ns = len(tg)
            tgf = torch.zeros(nk, dtype=torch.bool, device=query.device); tgf[:ns] = tg
            stf = torch.zeros(nk, dtype=torch.bool, device=query.device); stf[:ns] = True; H_ = query.shape[1]
            lt = torch.logsumexp(s_[0][..., tgf], -1)                                   # (H, nq)
            ltot = (torch.logsumexp(lt - torch.logsumexp(s_[0], -1), 0) - math.log(H_))[T0:]            # log head-mean share of all keys
            lin = (torch.logsumexp(lt - torch.logsumexp(s_[0][..., stf], -1), 0) - math.log(H_))[T0:]   # log head-mean share inside the store
            lmh = lin if LOSS == 'instore' else ltot; tau_ = TAUIN if LOSS == 'instore' else TAU
            lpn = s_[0].masked_fill(tgf, -1e30).log_softmax(-1)             # distribution over non-target keys, (H, nq, nk)
            if B['ref_mode']: B['ref'][module.layer_idx] = lpn.detach()
            else:
                rf = B['ref'][module.layer_idx]; kl = torch.where(tgf, torch.zeros_like(rf), rf.exp() * (rf - lpn)).sum(-1).mean()
                B['loss'].append(torch.relu(math.log(tau_) - lmh).mean() + LAM * kl); B['kl'].append(float(kl.detach()))
            B['mtr'].append(float(lmh.detach().exp().mean())); B['mtot'].append(float(ltot.detach().exp().mean()))
            query = query.detach()
        if B['masks'] is not None:   # evidence share of the last query (head mean), layer mean
            if Kr is None: Kr = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
            a = ((query[:, :, -1:].float() @ Kr.transpose(-1, -2)) * sc_ + m[-1:].float()).softmax(-1)[0, :, 0].mean(0)
            for nm, mk in B['masks'].items(): B['mass'][nm] = B['mass'].get(nm, 0.0) + float(a[:len(mk)][mk.to(a.device)].sum()) / len(FULL)
        return _sdpa(module, query, key, value, m[None, None], dropout=0.0, scaling=sc_, is_causal=False)
    return _o(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn
ON = [False]
class QLoRA(torch.nn.Module):
    """LoRA on q_proj; output masked to the query half of every head (Qwen3.5 q_proj = per head [query | gate])."""
    def __init__(s, base, r, hd, alpha=16):
        super().__init__(); s.base = base; s.sc = alpha / r
        s.A = torch.nn.Parameter(torch.zeros(r, base.in_features, device=DEV)); s.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=DEV))
        mk = torch.zeros(base.out_features // (2 * hd), 2 * hd); mk[:, :hd] = 1; s.register_buffer('mask', mk.flatten().to(DEV))
    @property
    def weight(s): return s.base.weight
    @property
    def bias(s): return s.base.bias
    @property
    def in_features(s): return s.base.in_features
    @property
    def out_features(s): return s.base.out_features
    def forward(s, x):
        y = s.base(x)
        if ON[0]: y = y + ((((x.float() @ s.A.t()) @ s.B.t()) * s.sc) * s.mask).to(y.dtype)
        return y
for p_ in model.parameters(): p_.requires_grad_(False)
LORA = []
def _pre(mod, args, kwargs):
    if B['train']:
        if 'hidden_states' in kwargs: kwargs['hidden_states'] = kwargs['hidden_states'].detach()
        else: args = (args[0].detach(),) + tuple(args[1:])
    return args, kwargs
def _post(mod, args, kwargs, out):
    if B['train']: return (out[0].detach(),) + tuple(out[1:]) if isinstance(out, tuple) else out.detach()
    return out
for li in FULL:
    at = lm.layers[li].self_attn; ql = QLoRA(at.q_proj, RANK, at.head_dim); at.q_proj = ql; LORA.append(ql)
    at.register_forward_pre_hook(_pre, with_kwargs=True); at.register_forward_hook(_post, with_kwargs=True)
assert len(LORA) == len(FULL) == 8
def lora_reset(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    for q in LORA:
        q.A.data = torch.randn(q.A.shape, device=DEV, generator=g) / math.sqrt(q.A.shape[1]); q.B.data.zero_(); q.A.requires_grad_(True); q.B.requires_grad_(True)
def lora_get(): return [(q.A.detach().cpu().clone(), q.B.detach().cpu().clone()) for q in LORA]
def lora_set(st):
    for q, (a, b) in zip(LORA, st): q.A.data = a.to(DEV).clone(); q.B.data = b.to(DEV).clone()
def params(): return [t for q in LORA for t in (q.A, q.B)]
def trim(cache, n, st):
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    restore(cache, st)
def prov(post, cache, mem, mp, text, tgt, lora_on, opt=None):
    """one provenance pass; trains if opt is given. Returns (loss, head/layer/position-mean share on target)."""
    sid = torch.tensor(proc.tokenizer.encode('\n' + text + SUFFIX + post, add_special_tokens=False), device=DEV)
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    st = snapshot(cache); n = set_mem(cache, mem); assert len(tgt) == n, (len(tgt), n)
    B.update(on=True, train=True, ref_mode=True, ref={}, tgt=tgt, loss=[], kl=[], mtr=[], mtot=[], calls=0, masks=None); ON[0] = False
    with torch.no_grad(): lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True)
    assert B['calls'] == len(FULL), B['calls']; base_share = float(np.mean(B['mtr']))
    trim(cache, n, st); st = snapshot(cache); n = set_mem(cache, mem)
    B.update(ref_mode=False, loss=[], kl=[], mtr=[], mtot=[], calls=0); ON[0] = lora_on
    with torch.set_grad_enabled(opt is not None):
        lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True)
        assert B['calls'] == len(FULL), B['calls']
        loss = torch.stack(B['loss']).mean()
        if opt is not None:
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params(), 1.0); opt.step()
    B.update(on=False, train=False, tgt=None, ref={}); ON[0] = False; mtr = float(np.mean(B['mtr'])); kl_ = float(np.mean(B['kl'])); B['last_tot'] = float(np.mean(B['mtot']))
    trim(cache, n, st); return float(loss), mtr, kl_, base_share
def probe(post, cache, mem, mp, q, lora=None, sdpa=True, masks=None):
    st = snapshot(cache); n = set_mem(cache, mem)
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + SUFFIX + post, add_special_tokens=False), device=DEV)
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    if lora is not None: lora_set(lora); ON[0] = True
    B.update(on=sdpa, calls=0, masks=masks if sdpa else None, mass={})
    with torch.no_grad(): lg = lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    if sdpa: assert B['calls'] == len(FULL), B['calls']
    B.update(on=False, masks=None); ON[0] = False; mass = B['mass']
    lg = model.lm_head(lg)[0].float(); lg = torch.stack([torch.logsumexp(lg[LET[x]], 0) for x in LETTERS])[:4].log_softmax(0)
    trim(cache, n, st); return lg.cpu().numpy().round(4).tolist(), {k: round(v, 5) for k, v in mass.items()}
def load(v):
    rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json'))
    s = rec['grp']; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1)
    with torch.no_grad():
        mem = [(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
        vc = restore_cache(rec['cache'])
    return rec, C, vc, mem, s['chunk'][:Cn].repeat_interleave(cnt)
def train_video(v):
    path = f'{OUTD}/lora/{v}_{TAG}.pt'
    if os.path.exists(path): return
    t0 = time.time(); rec, C, vc, mem, ch = load(v)
    QA = json.load(open(f'results/lvb_selfqa/{v}.json'))['qas'] if TEXT == 'selfqa' else None
    if QA is not None: assert len(QA) == len(C['captions']), (v, len(QA), len(C['captions']))
    segs = sorted(int(k) for k in torch.unique(ch).tolist() if 0 <= int(k) < len(C['captions']) and C['captions'][int(k)].strip() and (QA is None or QA[int(k)]))
    g = np.random.default_rng(zlib.crc32(v.encode())); g.shuffle(segs); tr, ho = segs[:NTRAIN], segs[NTRAIN:NTRAIN + NHELD]
    if len(ho) < 4: ho = tr[-4:]   # short videos: held-out falls back to the last training segments (flagged)
    perm = tr[1:] + tr[:1]        # tr is already in random order: segment tr[i] is trained toward tr[i+1] (never itself)
    def texts(k):
        if TEXT == 'desc': return [PREFIX + proc.tokenizer.decode(proc.tokenizer.encode(C['captions'][k].strip(), add_special_tokens=False)[:256])]
        return [re.sub(r'^Question:\s*', '', q_.strip()) for q_, _ in QA[k]]
    pairs = [(i, t_) for i, k in enumerate(tr) for t_ in texts(k)]   # (index into tr, training text)
    assert len(tr) >= 2 and all(a != b for a, b in zip(tr, perm)), (v, len(tr))
    torch.cuda.reset_peak_memory_stats()
    info = dict(video=v, n_segments=len(segs), n_train=len(tr), n_train_texts=len(pairs), n_held=len(ho), held_is_train=len(segs) < NTRAIN + 4, n_store=len(ch), loss=LOSS, text=TEXT)
    def held(lora):
        out, tot = [], []
        if lora is not None: lora_set(lora)
        for k in ho:
            for t_ in texts(k): out.append(prov(rec['post'], vc, mem, rec['mp'], t_, ch == k, lora is not None)[1]); tot.append(B['last_tot'])
        return round(float(np.mean(out)), 5), round(float(np.mean(tot)), 5)   # (share used by the loss, share of all keys)
    info['held share, no LoRA'], info['held total share, no LoRA'] = held(None)
    res = {}
    for nm, tgts in [('own', tr), ('shuffled', perm)]:
        lora_reset(0); opt = torch.optim.AdamW(params(), lr=LR, weight_decay=0.0); L, Ms, Ks = [], [], []; t1 = time.time(); go = np.random.default_rng(1)
        for ep in range(EPOCHS):
            for j in go.permutation(len(pairs)):   # same order for own and shuffled
                i, t_ = pairs[j]
                l_, m_, k_, b_ = prov(rec['post'], vc, mem, rec['mp'], t_, ch == tgts[i], True, opt); L.append(l_); Ms.append(m_); Ks.append(k_)
                if len(L) % 16 == 0: print(f'  {v} {nm} step {len(L)} loss {np.mean(L[-16:]):.4f} share {np.mean(Ms[-16:]):.5f} kl {np.mean(Ks[-16:]):.5f}', flush=True)
        res[nm] = lora_get(); w = max(1, len(L) // 8)
        info[f'{nm} loss first/last'] = [round(float(np.mean(L[:w])), 4), round(float(np.mean(L[-w:])), 4)]
        info[f'{nm} train share first/last'] = [round(float(np.mean(Ms[:w])), 5), round(float(np.mean(Ms[-w:])), 5)]
        info[f'{nm} held share'], info[f'{nm} held total share'] = held(res[nm]); info[f'{nm} sec'] = round(time.time() - t1, 1); info[f'{nm} sec/step'] = round((time.time() - t1) / max(1, len(L)), 3)
        info[f'{nm} kl first/last'] = [round(float(np.mean(Ks[:w])), 5), round(float(np.mean(Ks[-w:])), 5)]
        info[f'{nm} B norm'] = round(float(sum(b.norm() ** 2 for _, b in res[nm]) ** 0.5), 4)
    info['sec'] = round(time.time() - t0, 1); info['peak GB'] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    torch.save(dict(own=res['own'], shuffled=res['shuffled'], info=info), path + '.tmp'); os.replace(path + '.tmp', path)
    print('TRAIN', json.dumps(info), flush=True)
    del vc, mem, rec; torch.cuda.empty_cache()
def _rows(path):
    for l in open(path):
        try: yield json.loads(l)
        except Exception: continue
STRIDE = int(os.environ.get('STRIDE', '1'))   # pilot: every STRIDE-th video, split over the array parts
mine = ONLY if ONLY else ALLV[::STRIDE][PART::NP]
for v in mine: train_video(v)
done = set(r_['video'] for r_ in _rows(OUT) if r_.get('kind') == 'video') if os.path.exists(OUT) and os.path.getsize(OUT) else set()
fo = open(OUT, 'a')
for i, v in enumerate(mine):
    if v in done: continue
    t0 = time.time(); own = torch.load(f'{OUTD}/lora/{v}_{TAG}.pt', weights_only=False)
    ov = mine[(i + 1) % len(mine)] if len(mine) > 1 else None
    other = torch.load(f'{OUTD}/lora/{ov}_{TAG}.pt', weights_only=False)['own'] if ov else None
    rec, C, vc, mem, ch = load(v); rows = []
    qs = rec['questions'][:MAXQ] if MAXQ else rec['questions']
    for x in qs:
        aa, bb = sorted([float(x['a']), float(x['b'])]); ev = torch.tensor([k for k, (s0, e0) in enumerate(C['chunk_times']) if e0 > aa and s0 < bb] or [-1])
        evm = torch.isin(ch, ev); MK = {'evidence': evm, 'store': torch.ones(len(ch), dtype=torch.bool)}   # store share -> evidence enrichment = (evidence/store) / (n_evidence/n_store)
        r = dict(uid=x['uid'], video=v, answer=x['answer'], kind='q', other_video=ov, n_store=len(ch), n_evidence=int(evm.sum()), res={}, res_mass={})
        for nm, lo in [('store', None), ('store + own LoRA', own['own']), ('store + shuffled-provenance LoRA', own['shuffled'])] + ([('store + other-video LoRA', other)] if other else []):
            r['res'][nm], r['res_mass'][nm] = probe(rec['post'], vc, mem, rec['mp'], x['question'], lo, masks=MK)
        r['res']['store flash reference'] = probe(rec['post'], vc, mem, rec['mp'], x['question'], None, sdpa=False)[0]
        rows.append(json.dumps(r))
    fo.write(''.join(l + '\n' for l in rows) + json.dumps(dict(video=v, kind='video', n_q=len(rows), sec=round(time.time() - t0, 1), train=own['info'], shape_log=B['shape_log'][:2])) + '\n'); fo.flush(); os.fsync(fo.fileno())
    print(v, len(rows), '%.0fs' % (time.time() - t0), flush=True)
    del vc, mem, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
