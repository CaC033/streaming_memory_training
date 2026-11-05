src = open('lvb_store.py').read()
src = src.replace('FRACS = [0.01, 0.02, 0.05]', 'FRACS = [0.05]')
src = src.replace("ap.add_argument('--no_full', action='store_true')",
  "ap.add_argument('--no_full', action='store_true'); ap.add_argument('--cap', default='results/lvb_cap'); ap.add_argument('--lr', type=float, default=5e-4)\n"
  "ap.add_argument('--steps', type=int, default=4); ap.add_argument('--rank', type=int, default=16); ap.add_argument('--topk', type=int, default=12)")
helpers = r'''
import re, collections
ON = [False]
class LoRALin(torch.nn.Module):
    def __init__(s, base, r, alpha=32):
        super().__init__(); s.base = base; s.sc = alpha / r
        s.A = torch.nn.Parameter(torch.randn(r, base.in_features, device=DEV, dtype=torch.float32) / math.sqrt(base.in_features))
        s.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=DEV, dtype=torch.float32))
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
        if ON[0]: y = y + ((x.float() @ s.A.t()) @ s.B.t() * s.sc).to(y.dtype)
        return y
LORA = []
for i, layer in enumerate(lm.layers):
    for nm in ['gate_proj', 'up_proj', 'down_proj']:
        m = LoRALin(getattr(layer.mlp, nm), args.rank); setattr(layer.mlp, nm, m); LORA.append(m)
    if hasattr(layer, 'self_attn'):
        for nm in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
            m = LoRALin(getattr(layer.self_attn, nm), args.rank); setattr(layer.self_attn, nm, m); LORA.append(m)
for p in model.parameters(): p.requires_grad_(False)
def lora_reset():
    g = torch.Generator(device=DEV).manual_seed(0)
    for m in LORA:
        m.A.data = torch.randn(m.A.shape, device=DEV, generator=g) / math.sqrt(m.A.shape[1]); m.B.data.zero_(); m.A.requires_grad_(True); m.B.requires_grad_(True)
def lora_get(): return [(m.A.detach().cpu().clone(), m.B.detach().cpu().clone()) for m in LORA]
def lora_set(st):
    for m, (a, b) in zip(LORA, st): m.A.data = a.to(DEV).clone(); m.B.data = b.to(DEV).clone()
def mmss(s): s = int(s); return f'{s // 60:02d}:{s % 60:02d}'
def cap_texts(C): return [f'From {mmss(a)} to {mmss(b)}: {c}' for (a, b), c in zip(C['chunk_times'], C['captions'])]
def ntp_step(opt, text):
    ids = torch.tensor(proc.tokenizer.encode(text, add_special_tokens=False), device=DEV)[None]
    e = model.get_input_embeddings()(ids); p = torch.arange(ids.shape[1], device=DEV).view(1, 1, -1).expand(3, 1, -1)
    ON[0] = True
    h = lm(inputs_embeds=e, position_ids=p, use_cache=False).last_hidden_state
    loss = F.cross_entropy(model.lm_head(h[0, :-1]).float(), ids[0, 1:]); opt.zero_grad(); loss.backward(); opt.step(); ON[0] = False
    return float(loss)
def train_online(texts):          # chunk by chunk in time order, `steps` updates per caption (streaming-equivalent)
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []
    for t in texts:
        for _ in range(args.steps): ls.append(ntp_step(opt, t))
    return ls
def train_offline(texts, epochs=5):
    lora_reset(); opt = torch.optim.AdamW([q for m in LORA for q in (m.A, m.B)], lr=args.lr, weight_decay=0.0); ls = []
    for ep in range(epochs):
        for i in np.random.default_rng(ep).permutation(len(texts)): ls.append(ntp_step(opt, texts[i]))
    return ls
def tfidf_top(texts, q, k):
    tok = lambda s: re.findall(r'[a-z0-9]+', s.lower()); docs = [collections.Counter(tok(t)) for t in texts]; N = len(docs)
    df = collections.Counter(w for d in docs for w in d); qw = set(tok(q))
    sc = [sum((d[w] / max(1, sum(d.values()))) * math.log((N + 1) / (df[w] + 0.5)) for w in qw if w in d) for d in docs]
    return sorted(np.argsort(sc)[::-1][:k].tolist())
def ask_lora(S, cache, mem, mp, q, on):
    ON[0] = on
    with torch.no_grad(): r = ask(S, cache, mem, mp, q)
    ON[0] = False; return r
donor = None
for v in vids:'''
src = src.replace('\nfor v in vids:', helpers, 1)
# remove the 'stored random' store from mems and the full KV
src = src.replace("mems['stored random 5%'] = cat(store_rand)", "pass")
old_q = src[src.index("        for x in byv[v]:"):src.index("        fo.write(json.dumps(dict(video=v, kind='video'")]
new_q = '''        C = json.load(open(f'{args.cap}/{v}.json')); texts = cap_texts(C); assert len(texts) == nC, (len(texts), nC)
        store5 = mems['stored later-use 5%']; t3 = time.time()
        ls_on = train_online(texts); torch.cuda.synchronize(); t4 = time.time(); own_on = lora_get()
        ls_off = train_offline(texts); t5 = time.time(); own_off = lora_get()
        for x in byv[v]:
            q = x['question']; r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={})
            top = tfidf_top(texts, q, args.topk)
            q_ret = 'Notes written while watching earlier parts of the video:\\n' + '\\n'.join(texts[i] for i in top) + '\\n' + q
            q_all = 'Notes written while watching the video:\\n' + '\\n'.join(texts) + '\\n' + q
            r['res']['window only'] = ask_lora(S, cache, None, mp, q, False)
            r['res']['window + visual store 5%'] = ask_lora(S, cache, store5, mp, q, False)
            r['res']['window + visual store + retrieved captions'] = ask_lora(S, cache, store5, mp, q_ret, False)
            r['res']['window + visual store + all captions (exceeds window)'] = ask_lora(S, cache, store5, mp, q_all, False)
            lora_set(own_on)
            r['res']['window + caption LoRA (online)'] = ask_lora(S, cache, None, mp, q, True)
            r['res']['window + visual store + caption LoRA (online)'] = ask_lora(S, cache, store5, mp, q, True)
            r['res']['window + visual store + retrieved captions + caption LoRA (online)'] = ask_lora(S, cache, store5, mp, q_ret, True)
            lora_set(own_off)
            r['res']['window + caption LoRA (offline 5 epochs)'] = ask_lora(S, cache, None, mp, q, True)
            r['res']['window + visual store + caption LoRA (offline 5 epochs)'] = ask_lora(S, cache, store5, mp, q, True)
            if donor is not None:
                lora_set(donor)
                r['res']['window + caption LoRA (online, other video)'] = ask_lora(S, cache, None, mp, q, True)
                r['res']['window + visual store + caption LoRA (online, other video)'] = ask_lora(S, cache, store5, mp, q, True)
            r['n_store'] = int(store5[0][0].shape[2]); r['n_ret_tokens'] = len(proc.tokenizer.encode(q_ret)); r['n_all_tokens'] = len(proc.tokenizer.encode(q_all))
            fo.write(json.dumps(dict(r, kind='q')) + '\\n')
        donor = own_on
        fo.write(json.dumps(dict(video=v, kind='ttt', loss_online_first=round(float(np.mean(ls_on[:args.steps * 5])), 3), loss_online_last=round(float(np.mean(ls_on[-args.steps * 5:])), 3),
                                 loss_offline_last=round(float(np.mean(ls_off[-len(texts):])), 3), sec_train_online_per_chunk=round((t4 - t3) / nC, 3), sec_train_offline=round(t5 - t4, 1))) + '\\n')
'''
src = src.replace(old_q, new_q)
src = src.replace("del cache, cA, store, store_rand, mems, S", "del cache, cA, store, store_rand, mems, S, store5")
doc = src[:src.index('import os')]
src = src.replace(doc, '"""LVBench: text TTT (self-captions -> LoRA) combined with the visual detail store, all asked at video end with the 4K window.\nCaptions from lvb_cap.py (each 16 s chunk described alone). LoRA (r16, MLP of all layers + full-attention q/k/v/o) is trained by next-token loss on\n"From mm:ss to mm:ss: caption" chunk by chunk in time order (steps per chunk), and is active only on question tokens (window/store KV computed without it).\nPre-registered: own - other-video LoRA < +0.03 -> stop; store+LoRA - store < +0.02 or CI incl 0 -> no fusion gain; LoRA must beat retrieved captions\noverall or on integration types (counting / order / summary) to justify TTT; no loss on detail types vs store alone."""\n')
open('lvb_ttt.py', 'w').write(src); print('ok', src.count('ask_lora('))
