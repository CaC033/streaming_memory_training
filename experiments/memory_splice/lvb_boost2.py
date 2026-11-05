"""Per-entry and routed attention boost (follow-up of lvb_boost.py; forward only, no training).
Oracle per-entry: only the top-k evidence entries by the question's own attention are boosted.
Non-oracle: (a) self top-k: a first pass records the answer-position attention over the store, then its top-k entries are boosted;
(b) persona routing: 6 generic probe questions (one per LVBench question type) read the store once per video; the question is routed
to the probe whose store-attention distribution is most similar (cosine), and that probe's top-k entries are boosted. Also the probe of
the question's annotated type (routing headroom). Store unchanged.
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
Output: results/lvb_boost2/p{PART}.jsonl, one row per question + one 'video' row (resume per video)."""
import os, sys, json, math, time, re, collections, zlib
sys.argv = ['x', '--out', 'results/lvb_boost2/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
OUT = os.environ.get('OUT', f"results/lvb_boost2/p{os.environ.get('PART', '0')}.jsonl"); os.makedirs(os.path.dirname(OUT), exist_ok=True)
PART, NP = int(os.environ.get('PART', '0')), int(os.environ.get('NPARTS', '1'))
ONLY = [v for v in os.environ.get('VIDEOS', '').split(':') if v]
MAXQ = int(os.environ.get('MAXQ', '0'))
B = {'on': False, 'sdpa': False, 'bias': None, 'shape_log': [], 'calls': 0, 'masks': None, 'mass': None, 'rec': None, 'att': None}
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
        if B['rec'] is not None:   # layer-mean, head-mean attention of the last query over the first rec entries (the store)
            ql = query[:, :, -1:].float(); Kr = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
            a = ((ql @ Kr.transpose(-1, -2)) * sc_ + m[-1:].float()).softmax(-1)[0, :, 0].mean(0)[:B['rec']]
            B['att'] = a / len(FULL) if B['att'] is None else B['att'] + a / len(FULL)
        if B['masks'] is not None:   # attention share of the last query (mean over heads) on the evidence / random entries, after any bias
            ql = query[:, :, -1:].float(); Kr = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
            a = ((ql @ Kr.transpose(-1, -2)) * sc_ + m[-1:].float()).softmax(-1)[0, :, 0].mean(0)
            for nm, mk in B['masks'].items(): B['mass'][nm] = B['mass'].get(nm, 0.0) + float(a[:len(mk)][mk.to(a.device)].sum()) / len(FULL)
        return _sdpa(module, query, key, value, m[None, None], dropout=0.0, scaling=sc_, is_causal=False)
    return _o(module, query, key, value, attention_mask, **kw)
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_boost
def probe(post, cache, mem, mp, q, bias=None, sdpa=True, masks=None, rec=False):
    """bias: (n_store,) float tensor of log-alpha per store entry, or None. sdpa=False: the model's own flash path (as rep_flip)."""
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    if bias is not None: assert len(bias) == n, (len(bias), n)
    B['bias'] = bias; B['sdpa'] = sdpa; B['on'] = True; B['calls'] = 0; B['masks'] = masks if sdpa else None; B['mass'] = {}; B['rec'] = n if rec else None; B['att'] = None
    lg = lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    B['on'] = False; B['bias'] = None; mass = B['mass']; B['masks'] = None; att = B['att']; B['rec'] = None; B['att'] = None
    if sdpa: assert B['calls'] == len(FULL), B['calls']
    lg = model.lm_head(lg)[0].float(); lg = torch.stack([torch.logsumexp(lg[LET[x]], 0) for x in LETTERS])[:4].log_softmax(0)
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    restore(cache, st); out = lg.cpu().numpy().round(4).tolist()
    if rec: return out, att.float().cpu()
    return (out, {k: round(v, 5) for k, v in mass.items()}) if masks is not None else out

PROBES = {'entity recognition': 'Who is the person or what is the object shown at this moment of the video?',
          'key information retrieval': 'What text, number or detail is shown on the screen in this part of the video?',
          'event understanding': 'What happens in this part of the video?',
          'temporal grounding': 'When in the video does this event happen?',
          'reasoning': 'Why does this happen in the video?',
          'summarization': 'What is the whole video about?'}
PN = list(PROBES)
KO = [8, 32]; KS = [32, 128]; AL = [4, 16]; AO = [16, 64]
def topk_mask(score, k, within=None, gid=None):
    """top-k whole entries (groups): copies of one grouped entry are selected together; group score = summed attention of its copies"""
    gid = torch.arange(len(score)) if gid is None else gid
    G = int(gid.max()) + 1
    gs = torch.zeros(G).index_add_(0, gid, score.float())
    if within is not None:
        gw = torch.zeros(G, dtype=torch.bool); gw[gid[within]] = True; gs[~gw] = -1.0
    k = min(k, int((gs > -1).sum()))
    sel = torch.zeros(G, dtype=torch.bool)
    if k > 0: sel[gs.topk(k).indices] = True
    return sel[gid]
def rand_mask(k, gid, seed):
    G = int(gid.max()) + 1; g = torch.Generator().manual_seed(seed)
    sel = torch.zeros(G, dtype=torch.bool); sel[torch.randperm(G, generator=g)[:min(k, G)]] = True
    return sel[gid]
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
    with torch.no_grad():
        vc = restore_cache(rec['cache']); M = {}
        for kind in ['grp', 'tok']:
            s = rec[kind]; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1) if kind == 'grp' else torch.ones(Cn, dtype=torch.long)
            M[kind] = ([(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16)) for j in range(len(FULL))],
                       s['chunk'][:Cn].repeat_interleave(cnt), torch.arange(Cn).repeat_interleave(cnt))
        PA = {kind: {p: probe(rec['post'], vc, M[kind][0], rec['mp'], PROBES[p], rec=True)[1] for p in PN} for kind in M}
        PP = {kind: [[round(float(F.cosine_similarity(PA[kind][p][None], PA[kind][q_][None])), 4) for q_ in PN] for p in PN] for kind in M}
        qs = rec['questions'][:MAXQ] if MAXQ else rec['questions']
        for x in qs:
            aa, bb = sorted([float(x['a']), float(x['b'])]); ev = torch.tensor([k for k, (s0, e0) in enumerate(C['chunk_times']) if e0 > aa and s0 < bb] or [-1])
            qt = x.get('qtype'); qt = qt if isinstance(qt, str) else (qt or ['?'])[0]
            r = dict(uid=x['uid'], video=v, answer=x['answer'], qtype=qt, kind='q', res={}, route={}, route_sims={}, mass={}, nb={})
            for kind in ['grp', 'tok']:
                mem, ch, gid = M[kind]; evm = torch.isin(ch, ev); ne = int(evm.sum()); ns = len(ch)
                def pbm(mk, al, key_):
                    lg_, ms_ = probe(rec['post'], vc, mem, rec['mp'], x['question'], mk.float() * math.log(al), masks={'boosted': mk}); r['mass'][key_] = ms_['boosted']; r['nb'][key_] = [int(gid[mk].unique().numel()), int(mk.sum())]; return lg_
                lg0, a = probe(rec['post'], vc, mem, rec['mp'], x['question'], rec=True)
                r['res'][f'{kind} alpha 1'] = lg0
                for k in KO:
                    mk = topk_mask(a, k, evm, gid)
                    for al in AO:
                        r['res'][f'{kind} oracle top{k} x{al}'] = pbm(mk, al, f'{kind} oracle top{k} x{al}') if ne else lg0
                for k in KS:
                    mk = topk_mask(a, k, None, gid); rk = rand_mask(k, gid, int(zlib.crc32(f'{v}{x["uid"]}{kind}{k}'.encode())))
                    for al in AL:
                        r['res'][f'{kind} self top{k} x{al}'] = pbm(mk, al, f'{kind} self top{k} x{al}')
                        r['res'][f'{kind} random {k} x{al}'] = pbm(rk, al, f'{kind} random {k} x{al}')
                    r[f'{kind}_self_top{k}_evidence_share'] = round(float((mk & evm).sum()) / max(1, int(mk.sum())), 4)
                sims = {p: float(F.cosine_similarity(a[None], PA[kind][p][None])) for p in PN}
                pr = max(sims, key=sims.get); r['route'][kind] = pr; r['route_sims'][kind] = {p: round(s_, 4) for p, s_ in sims.items()}
                tt = qt if qt in PROBES else None; r['qtype_known'] = tt is not None
                for tag, p in [('routed', pr), ('true type', tt)]:
                    if p is None: continue
                    if tag == 'true type' and p == pr:
                        for al in AL: r['res'][f'{kind} persona true type x{al}'] = r['res'][f'{kind} persona routed x{al}']
                        r[f'{kind}_persona_true type_evidence_share'] = r[f'{kind}_persona_routed_evidence_share']; continue
                    mk = topk_mask(PA[kind][p], 128, None, gid)
                    for al in AL:
                        r['res'][f'{kind} persona {tag} x{al}'] = pbm(mk, al, f'{kind} persona {tag} x{al}')
                    r[f'{kind}_persona_{tag}_evidence_share'] = round(float((mk & evm).sum()) / max(1, int(mk.sum())), 4)
                r[f'{kind}_n_store'] = ns; r[f'{kind}_n_evidence'] = ne
            rows.append(json.dumps(r))
    fo.write(''.join(l + '\n' for l in rows) + json.dumps(dict(video=v, kind='video', n_q=len(rows), sec=round(time.time() - t0, 1), probe_cos=PP)) + '\n'); fo.flush(); os.fsync(fo.fileno())
    print(v, len(rows), '%.0fs' % (time.time() - t0), flush=True)
    del vc, M, rec, PA; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
