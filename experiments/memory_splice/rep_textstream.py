"""Representation analysis of read 1 in lvb_textstream (caption KV appended to the visual answer pass). For NV videos and all their questions:
answer-position attention share per full-attention layer over [caption store | caption window | visual store | visual window | question],
cosine of the answer-position hidden state to the baseline (visual + store) per layer, logit-lens p(correct) per layer; own vs other-video captions."""
import os, sys, json, math, time
sys.argv = ['x', '--out', 'results/rep_textstream/_dummy.jsonl', '--videos', '']
exec(open('lvb_textstream.py').read().split('def L(x)')[0])
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
NV = int(os.environ.get('NV', '8')); REC_ = {'on': False, 'cuts': None, 'out': {}}
_o = ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation]
def attn_rec(module, query, key, value, attention_mask, **kw):
    out = _o(module, query, key, value, attention_mask, **kw)
    if REC_['on'] and module.layer_idx in FULL:
        q = query.float()[:, :, -1:]; K = key.float(); K = K.repeat_interleave(q.shape[1] // K.shape[1], 1)
        a = ((q @ K.transpose(-1, -2)) * (kw.get('scaling') or getattr(module, 'scaling', None) or 1 / math.sqrt(q.shape[-1]))).softmax(-1)[0, :, 0]   # (h, nk)
        cuts = REC_['cuts'] + [a.shape[-1]]; REC_['out'][module.layer_idx] = [round(float(a[:, cuts[i]:cuts[i + 1]].sum(-1).mean()), 4) for i in range(len(cuts) - 1)]
    return out
ALL_ATTENTION_FUNCTIONS[model.config._attn_implementation] = attn_rec
def probe(post, cache, mem, mp, q, gold, cuts):
    st = snapshot(cache); n = set_mem(cache, mem) if mem is not None else 0
    REC_['cuts'] = [0] + cuts + [cache.layers[FULL[0]].keys.shape[2]]; REC_['on'] = True; REC_['out'] = {}
    sid = torch.tensor(proc.tokenizer.encode('\n' + q + "\nAnswer with the option's letter from the given choices directly." + post, add_special_tokens=False), device=DEV)
    p = (mp + 1 + torch.arange(len(sid), device=DEV)).view(1, 1, -1).expand(3, 1, -1)
    o = lm(inputs_embeds=model.get_input_embeddings()(sid[None]), position_ids=p, past_key_values=cache, use_cache=True, output_hidden_states=True)
    REC_['on'] = False; hs = [h[0, -1].float() for h in o.hidden_states]; lens = []
    for li, h in enumerate(hs[1:]):
        hn = lm.norm(h.to(torch.bfloat16)) if li < len(hs) - 2 else h.to(torch.bfloat16); lg = model.lm_head(hn).float()
        lens.append(round(float(torch.stack([torch.logsumexp(lg[LET[x]], 0) for x in LETTERS]).softmax(0)['ABCD'.index(gold)]), 4))
    for li in FULL:
        L_ = cache.layers[li]; L_.keys = L_.keys[:, :, n:]; L_.values = L_.values[:, :, n:]
    restore(cache, st); return dict(attn={str(k): v for k, v in REC_['out'].items()}, lens=lens), torch.stack(hs).cpu()
os.makedirs('results/rep_textstream', exist_ok=True); fo2 = open('results/rep_textstream/rep.jsonl', 'w')
for v in ALLV[::max(1, len(ALLV) // NV)][:NV]:
    rec = torch.load(f'{UC}/{v}.pt', weights_only=False); C = json.load(open(f'results/lvb_cap/{v}.json')); Co = json.load(open(f'results/lvb_cap/{OTHER[v]}.json'))
    with torch.no_grad():
        vc = restore_cache(rec['cache']); s = rec['grp']; Cn = min(4096, len(s['score'])); cnt = s['count'][:Cn].clamp(min=1).to(DEV)
        vmem = [(s['K'][j][:, :Cn].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16), s['V'][j][:, :Cn].to(DEV).repeat_interleave(cnt, 1)[None].to(torch.bfloat16)) for j in range(len(FULL))]
        nv = vmem[0][0].shape[2]; M = {}
        for who, Cx in [('own', None), ('other', Co)]:
            _, tkv, ts, _, _ = text_stream(C, Cx, rec['mp']); ns = 0 if ts is None else ts[0][0].shape[2]; nt = tkv[0][0].shape[2]
            M[who] = (cat(tkv, vmem), [ns, nt, nt + nv])          # caption store | caption window | visual store | visual window (+question)
        for x in rec['questions']:
            out = dict(uid=x['uid'], video=v, answer=x['answer'], qtype=x.get('qtype'), res={}, cos={})
            b, hb = probe(rec['post'], vc, vmem, rec['mp'], x['question'], x['answer'], [0, 0, nv]); out['res']['visual + store'] = b
            for who in ['own', 'other']:
                r_, h = probe(rec['post'], vc, M[who][0], rec['mp'], x['question'], x['answer'], M[who][1]); out['res'][f'+ {who} caption KV'] = r_
                out['cos'][f'+ {who} caption KV'] = F.cosine_similarity(hb, h, dim=-1).numpy().round(4).tolist()
            fo2.write(json.dumps(out) + '\n'); fo2.flush()
    print(v, len(rec['questions']), flush=True); del vc, vmem, M, rec; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)

