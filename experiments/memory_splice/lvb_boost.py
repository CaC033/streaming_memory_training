"""Oracle attention boost on evidence store entries (forward only, no training; OFFLINE mechanism check, uses annotated evidence).
Question: if the answer pass looks harder at the store entries that come from the annotated evidence chunks, does accuracy rise?
Setup = rep_flip.py / ms-56 baseline: results/ucache window cache + carried DeltaNet state; store = grouped representatives + count
(top 4096, copies) or most-used tokens (top 4096). Evidence entries = store entries whose chunk overlaps [a, b] (same as rep_flip).
At the 8 full-attention layers, for every query of the question pass, log(alpha) is added to the attention logits of the chosen
store entries (all heads). Conditions per store: alpha 1 (baseline), evidence x4/x16/x64/x256/x1024, random non-evidence entries of the same
count x16/x256/x1024 (control: any sharpening), evidence-only store (all other store entries removed), window only (no store).
The model runs flash_attention_2, which cannot take a float bias, so all compared conditions of the boost (alpha 1, boosts, random,
evidence only) run the 8 full-attention layers through torch SDPA with an explicit bottom-right causal mask (batch 1, no padding);
'flash reference' = the model's own flash path. Checks: 'alpha 1' (SDPA) vs 'flash reference' letter agreement, and 'flash reference' vs rep_flip logp.
Output: results/lvb_boost/p{PART}.jsonl, one row per question + one 'video' row (resume per video)."""
import os, sys, json, math, time, re, collections, zlib
sys.argv = ['x', '--out', 'results/lvb_boost/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
OUT = os.environ.get('OUT', f"results/lvb_boost/p{os.environ.get('PART', '0')}.jsonl"); os.makedirs(os.path.dirname(OUT), exist_ok=True)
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
ALPHAS = [4, 16, 64, 256, 1024]; RND = [16, 256, 1024]   # smoke: x16 moved evidence attention only from ~0.02% to ~0.3%
mine = ONLY if ONLY else ALLV[PART::NP]
def _rows(path):
    for l in open(path):
        try: yield json.loads(l)
        except Exception: continue
done = set(r_['video'] for r_ in _rows(OUT) if r_.get('kind') == 'video') if os.path.exists(OUT) and os.path.getsize(OUT) else set()
fo = open(OUT, 'a')
for v in mine:
    if v in done: continue
    t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json')); rows = []
    with torch.no_grad():
        vc = restore_cache(rec['cache']); M = {}
        for kind in ['grp', 'tok']:
            s = rec[kind]; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1) if kind == 'grp' else torch.ones(Cn, dtype=torch.long)
            M[kind] = ([(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16)) for j in range(len(FULL))],
                       s['chunk'][:Cn].repeat_interleave(cnt))
        qs = rec['questions'][:MAXQ] if MAXQ else rec['questions']
        for x in qs:
            aa, bb = sorted([float(x['a']), float(x['b'])]); ev = torch.tensor([k for k, (s0, e0) in enumerate(C['chunk_times']) if e0 > aa and s0 < bb] or [-1])
            r = dict(uid=x['uid'], video=v, answer=x['answer'], kind='q', res={})
            r['res']['window only'] = probe(rec['post'], vc, None, rec['mp'], x['question'])
            for kind in ['grp', 'tok']:
                mem, ch = M[kind]; evm = torch.isin(ch, ev); ne = int(evm.sum()); ns = len(ch)
                g = torch.Generator().manual_seed(int(zlib.crc32(f'{v}{x["uid"]}{kind}'.encode())))
                non = torch.nonzero(~evm).flatten(); rm = torch.zeros(ns, dtype=torch.bool)
                if ne > 0 and len(non) > 0: rm[non[torch.randperm(len(non), generator=g)[:ne]]] = True
                MK = {'evidence': evm, 'random': rm}; r['res_mass'] = r.get('res_mass', {})
                def pb(bias=None, key_=None):
                    lg_, ms_ = probe(rec['post'], vc, mem, rec['mp'], x['question'], bias, masks=MK); r['res_mass'][key_] = ms_; return lg_
                r['res'][f'{kind} alpha 1'] = pb(None, f'{kind} alpha 1')
                r['res'][f'{kind} flash reference'] = probe(rec['post'], vc, mem, rec['mp'], x['question'], sdpa=False)
                for a in ALPHAS:
                    r['res'][f'{kind} evidence x{a}'] = pb(evm.float() * math.log(a), f'{kind} evidence x{a}') if ne else r['res'][f'{kind} alpha 1']
                for a in RND:
                    r['res'][f'{kind} random x{a}'] = pb(rm.float() * math.log(a), f'{kind} random x{a}') if ne else r['res'][f'{kind} alpha 1']
                if ne:
                    idx = torch.nonzero(evm).flatten().to(DEV); emem = [(K[:, :, idx], V[:, :, idx]) for K, V in mem]
                    r['res'][f'{kind} evidence only'] = probe(rec['post'], vc, emem, rec['mp'], x['question'])
                else: r['res'][f'{kind} evidence only'] = r['res']['window only']
                r[f'{kind}_n_store'] = ns; r[f'{kind}_n_evidence'] = ne; r[f'{kind}_n_random'] = int(rm.sum())
            rows.append(json.dumps(r))
    fo.write(''.join(l + '\n' for l in rows) + json.dumps(dict(video=v, kind='video', n_q=len(rows), sec=round(time.time() - t0, 1), shape_log=B['shape_log'][:2])) + '\n'); fo.flush(); os.fsync(fo.fileno())
    print(v, len(rows), '%.0fs' % (time.time() - t0), flush=True)
    del vc, M, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
