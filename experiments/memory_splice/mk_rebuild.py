src = open('lvb_store.py').read()
src = src.replace('FRACS = [0.01, 0.02, 0.05]', 'FRACS = []; BUD = [2048, 4096, 8192, 12288]; CAPF = 0.2')
# keep later-use ranked top-20% per evicted chunk (indices + KV on CPU) instead of fixed fractions
old_ev = src[src.index("                        order = u.topk(o1 - o0).indices"):src.index("                apply_keep(cache, win, keep, P); win = keep")]
new_ev = '''                        order = u.topk(o1 - o0).indices; top = order[:max(1, int(CAPF * (o1 - o0)))]
                        ranked[kk] = dict(n=o1 - o0, loc=top.cpu(), kv=[(cache.layers[li].keys[:, :, top + o0].cpu(), cache.layers[li].values[:, :, top + o0].cpu()) for li in FULL])
'''
src = src.replace(old_ev, new_ev)
src = src.replace("store = {f: [] for f in FRACS}; store_rand = []", "store = {}; store_rand = []; ranked = {}")
helpers = r'''
VIS = {}
def pick(ranked, N):
    tot = sum(r['n'] for r in ranked.values()); fr = min(CAPF, N / max(tot, 1)); sel = {}
    for kk, r in ranked.items():
        m = int(round(fr * r['n']))
        if m > 0: sel[kk] = m
    return sel
def kv_store(ranked, sel):
    parts = [[(r['kv'][i][0][:, :, :sel[kk]], r['kv'][i][1][:, :, :sel[kk]]) for i in range(len(FULL))] for kk, r in sorted(ranked.items()) if kk in sel]
    return [(torch.cat([p[i][0] for p in parts], 2).to(DEV), torch.cat([p[i][1] for p in parts], 2).to(DEV)) for i in range(len(FULL))] if parts else None
def emb_of(S, kk, loc):          # input embeddings + positions of chunk kk's tokens at local indices loc (sorted), visual tokens from the vision encoder
    a, b = S['spans'][kk]; ids = S['ids'][a:b]; e = model.get_input_embeddings()(ids[None])[0].clone(); m = ids == VTOK
    if m.any():
        if kk not in VIS: VIS[kk] = vis(S, kk)
        e[m] = VIS[kk].to(e.dtype)
    loc = loc.sort().values.to(DEV); return e[loc], S['pos'][:, :, a:b][:, :, loc]
def feed(cache, E_, Pp, shift=0, bs=4096):
    for i in range(0, E_.shape[0], bs):
        cache = lm(inputs_embeds=E_[None, i:i + bs], position_ids=Pp[:, :, i:i + bs] - shift, past_key_values=cache, use_cache=True).past_key_values
    return cache
def sel_embs(S, ranked, sel):
    es, ps = [], []
    for kk in sorted(sel):
        e, p = emb_of(S, kk, ranked[kk]['loc'][:sel[kk]]); es.append(e); ps.append(p)
    return (torch.cat(es), torch.cat(ps, 2)) if es else (None, None)
def win_embs(S, win):
    es, ps = [], []
    for kk, _ in win:
        a, b = S['spans'][kk]; e, p = emb_of(S, kk, torch.arange(b - a)); es.append(e); ps.append(p)
    return torch.cat(es), torch.cat(ps, 2)
for v in vids:'''
src = src.replace('\nfor v in vids:', helpers, 1)
old_q = src[src.index("        cat = lambda parts:"):src.index("        fo.write(json.dumps(dict(video=v, kind='video'")]
new_q = '''        mp = maxpos(S, nC - 1); t2 = time.time(); arms = {}; info = {}; VIS.clear()
        for N in BUD:
            sel = pick(ranked, N); info[N] = sum(sel.values())
            arms[f'A stored KV {N} + window + carried state'] = ('kv', kv_store(ranked, sel))
        sel8 = pick(ranked, 8192); E8, P8 = sel_embs(S, ranked, sel8); EW, PW = win_embs(S, win)
        cB = copy.deepcopy(cache); shB = int(P8[:, :, 0].min()) - (mp + 1)
        cB = feed(cB, E8, P8, shift=shB); arms['B 8192 embeddings re-fed after window under carried state'] = ('cache', cB, mp + int(E8.shape[0]))
        for N in [4096, 8192, 12288]:
            sel = pick(ranked, N); En, Pn = sel_embs(S, ranked, sel); cC = copy.deepcopy(c0)
            cC = feed(cC, En, Pn); cC = feed(cC, EW, PW); arms[f'C fresh rebuild: {N} embeddings + window'] = ('cache', cC, mp)
        cW = feed(copy.deepcopy(c0), EW, PW); arms['C fresh rebuild: window only'] = ('cache', cW, mp)
        t3 = time.time()
        for x in byv[v]:
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={}, n_sel=info)
            r['res']['window only (carried state)'] = ask(S, cache, None, mp, x['question'])
            for name, arm in arms.items():
                if arm[0] == 'kv': r['res'][name] = ask(S, cache, arm[1], mp, x['question'])
                else: r['res'][name] = ask(S, arm[1], None, arm[2], x['question'])
            fo.write(json.dumps(dict(r, kind='q')) + '\\n')
        mems = None; store5 = None
        fo.write(json.dumps(dict(video=v, kind='rebuild', sec_stream=round(t2 - t1, 1), sec_build_arms=round(t3 - t2, 1), sec_q=round(time.time() - t3, 1))) + '\\n')
'''
src = src.replace(old_q, new_q)
src = src.replace("del cache, cA, store, store_rand, mems, S", "del cache, cA, store, store_rand, mems, S, arms, ranked")
doc = src[:src.index('import os')]
src = src.replace(doc, '"""Evo-1 pilot (training-free): answer-time fresh rebuild. LVBench 76 videos / 1114 q at video end, 4K window stream as lvb_store.\nSelection = per-chunk later-use ranking (in-house store rule), budget N tokens split proportionally over evicted chunks (question-agnostic; budget fraction\nset per video from its length). Arms: A stored KV (N = 2k/4k/8k/12k) + window + carried state; B the same 8k tokens as embeddings re-fed after the window\nunder the carried state (compute-matched); C zero state, prefill N embeddings at original positions + window embeddings, then the question (N = 4k/8k/12k).\nKill (pre-registered): C8k - A8k < +0.025 or CI incl 0; C8k - B8k <= 0; C8k - A2k (equal bytes) < +0.025 or CI incl 0; C12k <= C4k."""\n')
open('lvb_rebuild.py', 'w').write(src); print('ok', src.count('VIS'))
