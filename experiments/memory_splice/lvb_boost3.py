"""Card 1 (ideation run 7): non-oracle whole-chunk attention boost. The question picks chunks WITHOUT the answer or the evidence
annotation: (a) TF-IDF between the question (with options) and the model's own 16 s descriptions; (b) a question-free anticipation
score per chunk (leave-one-video-out logistic model on description features, results/lvb_boost3/anticip_scores.json); (c) both;
(d) the time stated in the question when there is one, else (a). All store entries of the chosen chunks get +log(alpha).
Controls: random chunks of the same number; oracle = evidence chunks (same path, as lvb_boost.py). Forward only, no training.
Original header of lvb_boost.py follows:
 (forward only, no training; OFFLINE mechanism check, uses annotated evidence).
Question: if the answer pass looks harder at the store entries that come from the annotated evidence chunks, does accuracy rise?
Setup = rep_flip.py / ms-56 baseline: results/ucache window cache + carried DeltaNet state; store = grouped representatives + count
(top 4096, copies) or most-used tokens (top 4096). Evidence entries = store entries whose chunk overlaps [a, b] (same as rep_flip).
At the 8 full-attention layers, for every query of the question pass, log(alpha) is added to the attention logits of the chosen
store entries (all heads). Conditions per store: alpha 1 (baseline), evidence x4/x16/x64/x256/x1024, random non-evidence entries of the same
count x16/x256/x1024 (control: any sharpening), evidence-only store (all other store entries removed), window only (no store).
The model runs flash_attention_2, which cannot take a float bias, so all compared conditions of the boost (alpha 1, boosts, random,
evidence only) run the 8 full-attention layers through torch SDPA with an explicit bottom-right causal mask (batch 1, no padding);
'flash reference' = the model's own flash path. Checks: 'alpha 1' (SDPA) vs 'flash reference' letter agreement, and 'flash reference' vs rep_flip logp.
Output: results/lvb_boost3/p{PART}.jsonl, one row per question + one 'video' row (resume per video)."""
import os, sys, json, math, time, re, collections, zlib
sys.argv = ['x', '--out', 'results/lvb_boost3/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
OUT = os.environ.get('OUT', f"results/lvb_boost3/p{os.environ.get('PART', '0')}.jsonl"); os.makedirs(os.path.dirname(OUT), exist_ok=True)
PART, NP = int(os.environ.get('PART', '0')), int(os.environ.get('NPARTS', '1'))
ONLY = [v for v in os.environ.get('VIDEOS', '').split(':') if v]
MAXQ = int(os.environ.get('MAXQ', '0'))
B = {'on': False, 'sdpa': False, 'bias': None, 'shape_log': [], 'calls': 0, 'masks': None, 'mass': None}
_o = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]   # memc loads the model with flash_attention_2
from transformers.integrations.sdpa_attention import sdpa_attention_forward as _sdpa
def attn_boost(module, query, key, value, attention_mask, **kw):
    """Boosted / reference calls go through torch SDPA with an explicit additive mask: flash-attention cannot take a float bias.
    The causal mask is bottom-right aligned (query i of the nq new tokens sees keys 0 .. nk-nq+i), as flash-attention does with a cache."""
    if B['on'] and B['sdpa'] and module.layer_idx in FULL:
        nq, nk = query.shape[2], key.shape[2]
        if len(B['shape_log']) < 2: B['shape_log'].append([nq, nk, None if attention_mask is None else list(attention_mask.shape), list(query.shape), list(key.shape)])
        i = torch.arange(nq, device=query.device)[:, None]; j = torch.arange(nk, device=query.device)[None, :]
        m = torch.zeros(nq, nk, dtype=query.dtype, device=query.device).masked_fill(j > (nk - nq) + i, float('-inf'))
        b = B['bias']
        if b is not None:
            bb = torch.zeros(nk, dtype=query.dtype, device=query.device); bb[:len(b)] = b.to(query.dtype); m = m + bb[None, :]
        B['calls'] += 1; sc_ = kw.get('scaling', getattr(module, 'scaling', None))
        if B['masks'] is not None:   # attention share of the last query (mean over heads) on the evidence / random entries, after any bias
            ql = query[:, :, -1:].float(); Kr = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
            a = ((ql @ Kr.transpose(-1, -2)) * sc_ + m[-1:].float()).softmax(-1)[0, :, 0].mean(0)
            for nm, mk in B['masks'].items(): B['mass'][nm] = B['mass'].get(nm, 0.0) + float(a[:len(mk)][mk.to(a.device)].sum()) / len(FULL)
        return _sdpa(module, query, key, value, m[None, None], dropout=0.0, scaling=sc_, is_causal=False)
    return _o(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_boost
def probe(post, cache, mem, mp, q, bias=None, sdpa=True, masks=None):
    """bias: (n_store,) float tensor of log-alpha per store entry, or None. sdpa=False: the model's own flash path (as rep_flip)."""
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    if bias is not None: assert len(bias) == n, (len(bias), n)
    B['bias'] = bias; B['sdpa'] = sdpa; B['on'] = True; B['calls'] = 0; B['masks'] = masks if sdpa else None; B['mass'] = {}
    lg = lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    B['on'] = False; B['bias'] = None; mass = B['mass']; B['masks'] = None
    if sdpa: assert B['calls'] == len(FULL), B['calls']
    lg = model.lm_head(lg)[0].float(); lg = torch.stack([torch.logsumexp(lg[LET[x]], 0) for x in LETTERS])[:4].log_softmax(0)
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    restore(cache, st); out = lg.cpu().numpy().round(4).tolist()
    return (out, {k: round(v, 5) for k, v in mass.items()}) if masks is not None else out

_A = json.load(open('results/lvb_boost3/anticip_scores.json')); assert _A['maxspan'] == 30, _A['maxspan']; ANT = _A['scores']
def tf_scores(texts, q):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d_ in docs for w in d_); qw = set(tok(q))
    return np.array([sum((d_[w] / max(1, sum(d_.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d_) for d_ in docs], float)
def z(a): a = np.asarray(a, float); return (a - a.mean()) / (a.std() + 1e-6)
def qtime(q):
    ts = []
    for m in re.finditer(r'\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b', q.split('\n(A)')[0]):
        h, mi, s = m.groups(); ts.append(int(h) * 3600 + int(mi) * 60 + int(s) if s else int(h) * 60 + int(mi))
    if not ts: return None
    return (ts[0] + ts[1]) / 2 if len(ts) >= 2 else ts[0]   # first range -> its midpoint
mine = ONLY if ONLY else ALLV[PART::NP]
def _rows(path):
    for l in open(path):
        try: yield json.loads(l)
        except Exception: continue
done = set(r_['video'] for r_ in _rows(OUT) if r_.get('kind') == 'video') if os.path.exists(OUT) and os.path.getsize(OUT) else set()
fo = open(OUT, 'a')
if os.path.exists(OUT) and os.path.getsize(OUT) and open(OUT, 'rb').read()[-1:] != b'\n': fo.write('\n'); fo.flush()
for v in mine:
    if v in done: continue
    t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json')); rows = []
    T = C['chunk_times']; nC = len(T); assert len(C['captions']) == nC; texts = [c_.strip() for c_ in C['captions']]   # caption bodies only (no timestamps)
    ant = np.array(ANT[v], float); assert len(ant) == nC, (len(ant), nC)
    ant_top = set(np.argsort(-ant)[:max(1, int(round(0.2 * nC)))].tolist())
    with torch.no_grad():
        vc = restore_cache(rec['cache']); M = {}
        for kind in ['grp', 'tok']:
            s = rec[kind]; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1) if kind == 'grp' else torch.ones(Cn, dtype=torch.long)
            M[kind] = ([(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16)) for j in range(len(FULL))],
                       s['chunk'][:Cn].repeat_interleave(cnt))
        qs = rec['questions'][:MAXQ] if MAXQ else rec['questions']
        for x in qs:
            aa, bb = sorted([float(x['a']), float(x['b'])]); evc = [k for k, (s0, e0) in enumerate(T) if e0 > aa and s0 < bb]
            assert '\n(A)' in x['question']
            qnt = re.sub(r'\d{1,3}:\d{2}(:\d{2})?', ' ', x['question'])
            tf = tf_scores(texts, qnt); comb = z(tf) + 0.5 * z(ant)
            rnd = np.random.default_rng(int(zlib.crc32(f'{v}{x["uid"]}'.encode())))
            tq = qtime(x['question'])
            n20 = len(ant_top)
            sel = {'tfidf top3': np.argsort(-tf)[:3].tolist(), 'tfidf top6': np.argsort(-tf)[:6].tolist(),
                   'combined top3': np.argsort(-comb)[:3].tolist(), 'anticipation top20pct': sorted(ant_top),
                   'random 3': rnd.choice(nC, 3, replace=False).tolist(), 'random 6': rnd.choice(nC, 6, replace=False).tolist(), 'random 20pct': rnd.choice(nC, n20, replace=False).tolist(),
                   'evidence (oracle)': evc}
            k0 = None if tq is None else next((k for k, (s0, e0) in enumerate(T) if s0 <= tq < e0), None)
            sel['time or tfidf top3'] = [k for k in (k0 - 1, k0, k0 + 1) if 0 <= k < nC] if k0 is not None else sel['tfidf top3']
            plan = [('tfidf top3', 16), ('tfidf top3', 4), ('tfidf top6', 16), ('combined top3', 16), ('anticipation top20pct', 4),
                    ('time or tfidf top3', 16), ('random 3', 16), ('random 3', 4), ('random 6', 16), ('random 20pct', 4), ('evidence (oracle)', 16)]
            r = dict(uid=x['uid'], video=v, answer=x['answer'], kind='q', res={}, mass={}, n_boosted={}, has_time=tq is not None, tq=tq, k0=k0, tf_max=round(float(tf.max()), 4),
                     hit={nm: int(len(set(c_) & set(evc)) > 0) for nm, c_ in sel.items()}, n_ev_chunks=len(evc))
            for kind in ['grp', 'tok']:
                mem, ch = M[kind]; assert int(ch.max()) < nC
                r['res'][f'{kind} alpha 1'] = probe(rec['post'], vc, mem, rec['mp'], x['question'])
                for nm, al in plan:
                    mk = torch.isin(ch, torch.tensor(sel[nm] or [-1]))
                    key = f'{kind} {nm} x{al}'
                    r['n_boosted'][key] = int(mk.sum())
                    if int(mk.sum()) == 0: r['res'][key] = r['res'][f'{kind} alpha 1']; r['mass'][key] = 0.0; continue
                    lg_, ms_ = probe(rec['post'], vc, mem, rec['mp'], x['question'], mk.float() * math.log(al), masks={'boosted': mk})
                    r['res'][key] = lg_; r['mass'][key] = ms_['boosted']
                r[f'{kind}_n_store'] = len(ch); r[f'{kind}_n_evidence'] = int(torch.isin(ch, torch.tensor(evc or [-1])).sum())
            rows.append(json.dumps(r))
    fo.write(''.join(l + '\n' for l in rows) + json.dumps(dict(video=v, kind='video', n_q=len(rows), sec=round(time.time() - t0, 1))) + '\n'); fo.flush(); os.fsync(fo.fileno())
    print(v, len(rows), '%.0fs' % (time.time() - t0), flush=True)
    del vc, M, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
