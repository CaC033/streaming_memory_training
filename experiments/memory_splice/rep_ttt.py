"""Representation analysis of the question-answer TTT damage. For a few LVBench videos (results/ucache), train two online write variants
(MLP + attention, letter targets; MLP only, letter targets) and use the previous video's LoRA as the other-video control. For each question and
condition record: (1) attention of the answer-position query (and mean over question tokens) in each of the 8 full-attention layers, split into
store / 4K window / question text; (2) logit-lens probability of the correct letter at every layer; (3) cosine between the base and LoRA hidden state
at every layer (answer position); (4) answer entropy."""
import os, sys, json, math, time
sys.argv = ['x', '--out', 'results/rep_ttt/_train.jsonl', '--videos', '']
exec(open('lvb_ttt2.py').read().split('VARIANTS = ')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
NV = int(os.environ.get('NV', '4'))
REC = {'on': False, 'n_store': 0, 'n_ctx': 0, 'out': {}}
_orig = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn_rec(module, query, key, value, attention_mask, **kw):
    out = _orig(module, query, key, value, attention_mask, **kw)
    if REC['on'] and module.layer_idx in FULL:
        q = query.float(); K = key.float(); rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1)
        nq = q.shape[2]; nk = K.shape[2]; s = (q @ K.transpose(-1, -2)) * (kw.get('scaling') or getattr(module, 'scaling', None) or 1 / math.sqrt(q.shape[-1]))
        causal = torch.ones(nq, nk, dtype=torch.bool, device=DEV).tril(nk - nq); s = s.masked_fill(~causal, -1e30); a = s.softmax(-1)[0]   # (h, nq, nk)
        ns, nc = REC['n_store'], REC['n_ctx']
        def split(x): return [float(x[..., :ns].sum(-1).mean()), float(x[..., ns:nc].sum(-1).mean()), float(x[..., nc:].sum(-1).mean())]
        REC['out'][module.layer_idx] = dict(last=split(a[:, -1]), mean=split(a))
    return out
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_rec
LETTER_IDS = None
def probe(S, cache, mem, mp, q, on, gold):
    ON[0] = on; st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    REC['n_store'] = n; REC['n_ctx'] = cache.layers[FULL[0]].keys.shape[2]; REC['on'] = True; REC['out'] = {}
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + S['post'], add_special_tokens=False), device=DEV)
    with torch.no_grad():
        e = model.get_input_embeddings()(sid[None]); p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
        o = lm(inputs_embeds=e, position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=True)
        hs = [h[0, -1].float() for h in o.hidden_states]
        lens = []
        for li, h in enumerate(hs[1:]):
            hn = lm.norm(h.to(torch.bfloat16)) if li < len(hs) - 2 else h.to(torch.bfloat16)
            lg = model.lm_head(hn).float(); l4 = torch.stack([torch.logsumexp(lg[LET[L]], 0) for L in LETTERS]).log_softmax(0)
            lens.append(round(float(l4['ABCD'.index(gold)].exp()), 4))
        fin = torch.stack([torch.logsumexp(model.lm_head(o.last_hidden_state[0, -1])[LET[L]].float(), 0) for L in LETTERS]).log_softmax(0)
    REC['on'] = False
    for li in FULL:
        L = cache.layers[li]; L.keys = L.keys[:, :, n:]; L.values = L.values[:, :, n:]
    restore(cache, st); ON[0] = False
    return dict(attn={str(k): v for k, v in REC['out'].items()}, lens=lens, final=fin.cpu().numpy().round(4).tolist(), ent=float(-(fin.exp() * fin).sum())), torch.stack(hs).cpu()
VAR = [('MLP + attention', 'online', 'all', 'letter'), ('MLP only', 'online', 'mlp', 'letter')]
vids = sorted([f[:-3] for f in os.listdir(UC) if f.endswith('.pt')], key=lambda f: os.path.getmtime(f'{UC}/{f}.pt'))[:NV]
print('videos', vids, flush=True); fo2 = open('results/rep_ttt/rep.jsonl', 'w'); donor = {}
for v in vids:
    rec = torch.load(f'{UC}/{v}.pt', weights_only=False); cache = restore_cache(rec['cache']); S = {'post': rec['post']}; mp = rec['mp']
    s = rec['tok']; store = [(s['K'][j][None].to(DEV, torch.bfloat16), s['V'][j][None].to(DEV, torch.bfloat16)) for j in range(len(FULL))]
    texts = cap_texts(json.load(open(f'results/lvb_cap/{v}.json'))); QA = json.load(open(f'results/lvb_selfqa/{v}.json'))['qas']
    own = {}
    for name, mode, scope, target in VAR:
        t0 = time.time(); train(texts, QA, mode, scope, target); own[name] = lora_get(); print(v, name, 'trained %.0fs' % (time.time() - t0), flush=True)
    for x in rec['questions']:
        out = dict(uid=x['uid'], video=v, answer=x['answer'], qtype=x['qtype'], res={}, cos={})
        base, hb = probe(S, cache, store, mp, x['question'], False, x['answer']); out['res']['base'] = base
        out['res']['base, window only'] = probe(S, cache, None, mp, x['question'], False, x['answer'])[0]
        for name, *_ in VAR:
            for who, w in [('own', own[name]), ('other', donor.get(name))]:
                if w is None: continue
                lora_set(w); r, h = probe(S, cache, store, mp, x['question'], True, x['answer']); out['res'][f'{who} LoRA ({name})'] = r
                out['cos'][f'{who} LoRA ({name})'] = F.cosine_similarity(hb, h, dim=-1).numpy().round(4).tolist()
        fo2.write(json.dumps(out) + '\n'); fo2.flush()
    donor = own; print(v, 'questions', len(rec['questions']), flush=True)
    del cache, store, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
