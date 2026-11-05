"""Representation analysis on the questions that flip between conditions (read-only, no training).
For every question of the selected videos: answer-position attention (mean over heads, per full-attention layer) on
  visual store entries from the evidence chunks vs all visual store entries      (grouped representatives + count 4096; most-used tokens 4096)
  caption KV tokens from the evidence chunks vs all caption KV tokens            (own caption KV of the text stream, as in ms-56)
  retrieved note lines from the evidence chunks vs all retrieved notes            (retrieved caption text, TF-IDF top 12, as in ms-56)
Enrichment = (attention share of the evidence items) / (their share of the items). Uses results/ucache and results/lvb_cap."""
import os, sys, json, math, time, re, collections
sys.argv = ['x', '--out', 'results/rep_flip/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
OUT = os.environ.get('OUT', 'results/rep_flip/p0.jsonl'); os.makedirs(os.path.dirname(OUT), exist_ok=True)
PART, NP = int(os.environ.get('PART', '0')), int(os.environ.get('NPARTS', '1'))
REC = {'on': False, 'masks': None, 'out': {}}
_o = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn_rec(module, query, key, value, attention_mask, **kw):
    out = _o(module, query, key, value, attention_mask, **kw)
    if REC['on'] and module.layer_idx in FULL:
        q = query.float()[:, :, -1:]; K = key.float().repeat_interleave(query.shape[1] // key.shape[1], 1)
        a = ((q @ K.transpose(-1, -2)) * (kw.get('scaling') or getattr(module, 'scaling', None) or 1 / math.sqrt(q.shape[-1]))).softmax(-1)[0, :, 0].mean(0)   # (nk,)
        REC['out'][module.layer_idx] = {nm: round(float(a[m[:a.shape[0]]].sum()), 5) for nm, m in REC['masks'].items()}
    return out
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_rec
def probe(post, cache, mem, mp, q, masks_fn):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
    nk = cache.layers[FULL[0]].keys.shape[2] + len(sid); REC['masks'] = masks_fn(n, cache.layers[FULL[0]].keys.shape[2], nk); REC['on'] = True; REC['out'] = {}
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    lg = lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    lg = model.lm_head(lg)[0].float(); lg = torch.stack([torch.logsumexp(lg[LET[x]], 0) for x in LETTERS])[:4].log_softmax(0)
    REC['on'] = False
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    restore(cache, st); return dict(attn={str(k): v for k, v in REC['out'].items()}, logp=lg.cpu().numpy().round(4).tolist())
def text_stream_ids(C, mp):
    """same as lvb_textstream.text_stream, also returning the chunk id of every caption KV token (store first, then window)"""
    ids0 = torch.tensor(proc.tokenizer.encode(TPRE, add_special_tokens=False), device=DEV); TOK = cap_tokens(C, None)
    base = max(0, mp - len(ids0) - sum(len(t) for t in TOK)); p0 = (base + torch.arange(len(ids0), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    cache = lm(inputs_embeds=model.get_input_embeddings()(ids0[None]), position_ids=p0, use_cache=True).past_key_values; P = len(ids0); pos = base + P; win = []; use = {}; store = []
    for k in range(len(TOK)):
        ids = torch.tensor(TOK[k], device=DEV); n = len(ids); p = (pos + torch.arange(n, device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        CAP['on'] = True; CAP['H'] = {}; cache = lm(inputs_embeds=model.get_input_embeddings()(ids[None]), position_ids=p, past_key_values=cache, use_cache=True).past_key_values; CAP['on'] = False; H = CAP['H']
        pos += n; win.append((k, n)); off = P; pos_in = {}
        for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
        for kk in pos_in:
            if kk == k: continue
            o0, o1 = pos_in[kk]; tot = 0
            for li in FULL: tot = tot + att(queries(H, li, p, n=min(128, n)), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
            use[kk] = use.get(kk, 0) + tot
        keep = keep_recent(win, args.wt)
        if len(keep) < len(win):
            for kk, nn_ in win:
                if kk in {x for x, _ in keep}: continue
                o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV))
                store.append((u.float().cpu(), [(cache.layers[li].keys[0, :, o0:o1].half().cpu(), cache.layers[li].values[0, :, o0:o1].half().cpu()) for li in FULL], torch.full((o1 - o0,), kk)))
                if sum(len(s[0]) for s in store) > 2 * args.st: store = prune_ids(store)
            apply_keep(cache, win, keep, P); win = keep
    store = prune_ids(store)
    sch = torch.cat([s[2] for s in store]) if store else torch.zeros(0, dtype=torch.long)
    mem = None if not store else [(torch.cat([s[1][j][0] for s in store], 1)[None].to(DEV, torch.bfloat16), torch.cat([s[1][j][1] for s in store], 1)[None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    wkv = [(cache.layers[li].keys[:, :, P:].clone(), cache.layers[li].values[:, :, P:].clone()) for li in FULL]
    wch = torch.cat([torch.full((nn_,), kk) for kk, nn_ in win])
    return cat(mem, wkv), torch.cat([sch, wch])
def prune_ids(store):
    if not store: return store
    sc = torch.cat([s[0] for s in store])
    if len(sc) <= args.st: return store
    keep = torch.zeros(len(sc), dtype=torch.bool); keep[sc.topk(args.st).indices] = True; out = []; o = 0
    for u, kv, ch in store:
        m = keep[o:o + len(u)]; o += len(u)
        if m.any(): out.append((u[m], [(K[:, m], V[:, m]) for K, V in kv], ch[m]))
    return out
mine = ALLV[PART::NP]; fo2 = open(OUT, 'a'); done = set(json.loads(l)['video'] for l in open(OUT)) if os.path.exists(OUT) and os.path.getsize(OUT) else set()
for v in mine:
    if v in done: continue
    t0 = time.time(); rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json'))
    with torch.no_grad():
        vc = restore_cache(rec['cache']); M = {}
        for kind in ['grp', 'tok']:
            s = rec[kind]; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1) if kind == 'grp' else torch.ones(Cn, dtype=torch.long)
            M[kind] = ([(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt.to(DEV), 1)[None].to(torch.bfloat16)) for j in range(len(FULL))],
                       s['chunk'][:Cn].repeat_interleave(cnt))
        ckv, cch = text_stream_ids(C, rec['mp']); nc = len(cch)
        texts = [f"From {mmss(a)} to {mmss(b)}: {c_.strip()}" for (a, b), c_ in zip(C['chunk_times'], C['captions'])]
        for x in rec['questions']:
            aa, bb = sorted([float(x['a']), float(x['b'])]); ev = torch.tensor([k for k, (s0, e0) in enumerate(C['chunk_times']) if e0 > aa and s0 < bb] or [-1])
            r = dict(uid=x['uid'], video=v, answer=x['answer'], res={})
            for kind in ['grp', 'tok']:
                mem, ch = M[kind]; evm = torch.isin(ch, ev)
                def mf(n, nctx, nk, evm=evm):
                    z = torch.zeros(nk, dtype=torch.bool, device=DEV); sto = z.clone(); sto[:n] = True; e = z.clone(); e[:n] = evm.to(DEV); w = z.clone(); w[n:nctx] = True; qq = z.clone(); qq[nctx:] = True
                    return {'store': sto, 'store evidence': e, 'window': w, 'question': qq}
                r['res'][kind] = probe(rec['post'], vc, mem, rec['mp'], x['question'], mf); r['res'][kind]['n_store'] = int(len(ch)); r['res'][kind]['n_store_evidence'] = int(evm.sum())
            gm, gch = M['grp']; cevm = torch.isin(cch, ev)
            def mf2(n, nctx, nk):
                z = torch.zeros(nk, dtype=torch.bool, device=DEV); c_ = z.clone(); c_[:nc] = True; ce = z.clone(); ce[:nc] = cevm.to(DEV); sto = z.clone(); sto[nc:n] = True
                se = z.clone(); se[nc:n] = torch.isin(gch, ev).to(DEV); w = z.clone(); w[n:nctx] = True; qq = z.clone(); qq[nctx:] = True
                return {'caption': c_, 'caption evidence': ce, 'store': sto, 'store evidence': se, 'window': w, 'question': qq}
            r['res']['grp + caption KV'] = probe(rec['post'], vc, cat(ckv, gm), rec['mp'], x['question'], mf2); r['res']['grp + caption KV']['n_caption'] = nc; r['res']['grp + caption KV']['n_caption_evidence'] = int(cevm.sum())
            top = tfidf_top(texts, x['question'], 12); head = 'Notes written while watching earlier parts of the video:\n'; lines = [texts[i] for i in top]
            q_ret = head + '\n'.join(lines) + '\n' + x['question']
            offs = [len(proc.tokenizer.encode('\n' + head + '\n'.join(lines[:i]) + ('\n' if i else ''), add_special_tokens=False)) for i in range(len(lines) + 1)]
            offs[-1] = len(proc.tokenizer.encode('\n' + head + '\n'.join(lines), add_special_tokens=False))
            evl = [i in set(ev.tolist()) for i in top]
            def mf3(n, nctx, nk):
                z = torch.zeros(nk, dtype=torch.bool, device=DEV); nt = z.clone(); ne = z.clone()
                for i in range(len(lines)):
                    nt[nctx + offs[i]:nctx + offs[i + 1]] = True
                    if evl[i]: ne[nctx + offs[i]:nctx + offs[i + 1]] = True
                sto = z.clone(); sto[:n] = True; se = z.clone(); se[:n] = torch.isin(gch, ev).to(DEV); w = z.clone(); w[n:nctx] = True; qq = z.clone(); qq[nctx:] = True; qq &= ~nt
                return {'notes': nt, 'notes evidence': ne, 'store': sto, 'store evidence': se, 'window': w, 'question': qq}
            r['res']['grp + retrieved notes'] = probe(rec['post'], vc, gm, rec['mp'], q_ret, mf3); r['res']['grp + retrieved notes']['n_notes_evidence_lines'] = int(sum(evl))
            fo2.write(json.dumps(r) + '\n'); fo2.flush()
    print(v, len(rec['questions']), '%.0fs' % (time.time() - t0), flush=True); del vc, M, ckv, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)

