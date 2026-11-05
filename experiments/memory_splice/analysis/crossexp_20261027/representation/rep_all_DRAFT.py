"""DRAFT — NOT REVIEWED, NOT SUBMITTED (crossexp_20261027 representation track).
Fills the representation gaps found in the cross-experiment analysis, for ALL 1114 LVBench questions (results/ucache + results/lvb_cap):
  1. answer-position hidden states, all 33 layers, fp16, saved to .pt (rep_textstream / rep_ttt only cover 122 / 58 questions)
  2. full 4-option logit lens per layer (existing files only store p(correct), so 'layer where the correct option overtakes' cannot be computed)
  3. per-HEAD attention share on store / store evidence / window / question for the 8 full-attention layers, UNROUNDED
     (rep_flip averages heads and rounds shares to 5 decimals; 6-9% of evidence shares sit at the rounding floor)
  4. the same for + own caption KV and + other-video caption KV (content control), and for evidence x16 boost (SDPA path)
Conditions: grp (4096 representatives expanded by count, as rep_flip), grp + own caption KV, grp + other-video caption KV, grp evidence x16 (SDPA).
Must be checked against rep_flip.py (reference) by a second agent before submission (DESIGN.md 6.3). Reproduction gate: grp logp must equal rep_flip p*.jsonl to 1e-3.
Env: PART, NPARTS, OUT. Resumes per video. Forward only -> gpu-h100 allowed; include gpu-a100-preempt; parts < 1 h.
Expected cost (estimate from rep_flip: 4 conditions x 1114 q ran in ~30 min per part on 4 parts): 4 conditions + hidden states ~ 3-4 GPU-h total, 10 parts of ~20-25 min.
Storage: hidden states 1114 q x 4 cond x 33 layers x 4096 x 2 B ~ 1.2 GB; per-head shares 1114 x 4 x 8 layers x 32 heads x 4 regions floats ~ 18 MB.
"""
import os, sys, json, math, time
sys.argv = ['x', '--out', 'results/rep_all/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])          # same prelude as rep_flip.py / rep_textstream.py
_src = open('rep_flip.py').read(); exec('def text_stream_ids' + _src.split('def text_stream_ids')[1].split('\nmine = ')[0])   # text_stream_ids + prune_ids, verbatim from rep_flip.py
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward
OUT = os.environ.get('OUT', 'results/rep_all/p0.jsonl'); os.makedirs(os.path.dirname(OUT), exist_ok=True); HS_DIR = OUT[:-6] + '_hs'; os.makedirs(HS_DIR, exist_ok=True)
PART, NP = int(os.environ.get('PART', '0')), int(os.environ.get('NPARTS', '1'))
REC = {'on': False, 'masks': None, 'out': {}, 'bias': None}
_o = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn_rec(module, query, key, value, attention_mask, **kw):
    if REC['bias'] is not None and module.layer_idx in FULL:        # evidence boost: SDPA with additive log(alpha) on evidence keys (as lvb_boost.py)
        nq, nk = query.shape[2], key.shape[2]
        m = torch.full((nq, nk), float('-inf'), device=query.device).triu(nk - nq + 1)
        m = m + REC['bias'][:nk][None]
        out = sdpa_attention_forward(module, query, key, value, m[None, None].to(query.dtype), **kw)
    else:
        out = _o(module, query, key, value, attention_mask, **kw)
    if REC['on'] and module.layer_idx in FULL:
        q = query.float()[:, :, -1:]; K = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
        s = (q @ K.transpose(-1, -2)) * (kw.get('scaling') or getattr(module, 'scaling', None) or 1 / math.sqrt(q.shape[-1]))
        if REC['bias'] is not None: s = s + REC['bias'][:s.shape[-1]]
        a = s.softmax(-1)[0, :, 0]                                     # (heads, nk) — per head, NOT averaged
        REC['out'][module.layer_idx] = {nm: a[:, mm[:a.shape[1]]].sum(-1).cpu().tolist() for nm, mm in REC['masks'].items()}
    return out
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_rec
def probe(post, cache, mem, mp, q, masks_fn, bias_fn=None):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
    nctx = cache.layers[FULL[0]].keys.shape[2]; nk = nctx + len(sid); REC['masks'] = masks_fn(n, nctx, nk)
    REC['bias'] = bias_fn(n, nk) if bias_fn else None; REC['on'] = True; REC['out'] = {}
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    o = lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=True)
    REC['on'] = False; REC['bias'] = None
    hs = torch.stack([h[0, -1] for h in o.hidden_states]).half().cpu()          # (33, 4096)
    lens = []
    for li, h in enumerate(o.hidden_states[1:]):
        hn = lm.norm(h[0, -1]) if li < len(o.hidden_states) - 2 else h[0, -1]
        lg = model.lm_head(hn).float(); lens.append(torch.stack([torch.logsumexp(lg[LET[x]], 0) for x in LETTERS])[:4].log_softmax(0).cpu().tolist())
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    restore(cache, st)
    return dict(attn={str(k): v for k, v in REC['out'].items()}, lens4=lens, logp=lens[-1]), hs   # logp NOT rounded
mine = ALLV[PART::NP]; fo = open(OUT, 'a'); done = set(json.loads(l)['video'] for l in open(OUT)) if os.path.getsize(OUT) else set()
for v in mine:
    if v in done: continue
    t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json')); Co = json.load(open(f'results/lvb_cap/{OTHER[v]}.json'))
    with torch.no_grad():
        vc = restore_cache(rec['cache']); s = rec['grp']; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1)
        gm = [(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
        gch = s['chunk'][:Cn].repeat_interleave(cnt)
        ckv_own, cch_own = text_stream_ids(C, rec['mp'])
        ckv_oth, _ = text_stream_ids(Co, rec['mp'])          # TODO reviewer: confirm text_stream_ids(Co, ...) reproduces lvb_textstream's other-video caption stream (rep_textstream used text_stream(C, Co, mp))
        HS = {}
        for x in rec['questions']:
            aa, bb = sorted([float(x['a']), float(x['b'])]); ev = torch.tensor([k for k, (s0, e0) in enumerate(C['chunk_times']) if e0 > aa and s0 < bb] or [-1])
            evm = torch.isin(gch, ev).to(DEV); r = dict(uid=x['uid'], video=v, answer=x['answer'], n_store=int(len(gch)), n_store_evidence=int(evm.sum()), res={})
            def mf(n, nctx, nk, off=0):
                z = torch.zeros(nk, dtype=torch.bool, device=DEV); d = {}
                if off: d['caption'] = z.clone(); d['caption'][:off] = True
                d['store'] = z.clone(); d['store'][off:n] = True; d['store evidence'] = z.clone(); d['store evidence'][off:n] = evm
                d['window'] = z.clone(); d['window'][n:nctx] = True; d['question'] = z.clone(); d['question'][nctx:] = True; return d
            r['res']['grp'], HS[(x['uid'], 'grp')] = probe(rec['post'], vc, gm, rec['mp'], x['question'], mf)
            for who, ckv in [('own', ckv_own), ('other', ckv_oth)]:
                nc = ckv[0][0].shape[2]
                r['res'][f'grp + {who} caption KV'], HS[(x['uid'], who)] = probe(rec['post'], vc, cat(ckv, gm), rec['mp'], x['question'], lambda n, nctx, nk, nc=nc: mf(n, nctx, nk, off=nc))
            if evm.any():
                def bf(n, nk):
                    b = torch.zeros(nk, device=DEV); b[:n][evm] = math.log(16.0); return b
                r['res']['grp evidence x16 (SDPA)'], HS[(x['uid'], 'x16')] = probe(rec['post'], vc, gm, rec['mp'], x['question'], mf, bf)
            fo.write(json.dumps(r) + '\n'); fo.flush()
        torch.save(HS, f'{HS_DIR}/{v}.pt')
    print(v, len(rec['questions']), '%.0fs' % (time.time() - t0), flush=True); del vc, gm, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
