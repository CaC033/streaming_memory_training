src = open('lvb_store.py').read()
src = src.replace('FRACS = [0.01, 0.02, 0.05]', "FRACS = []; BUDS = [0.01, 0.02]; KEEPF = 0.05")
src = src.replace("from memc3 import *", "from memc3 import *\nfrom transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as _rope")
helpers = r'''
import glob as _g
U974 = {json.loads(l)['uid'] for f in _g.glob('results/lvb_fact/p*.jsonl') for l in open(f) if json.loads(l).get('kind') == 'q'}
def rot(x, pos, inv=False):
    cos, sin = lm.rotary_emb(torch.zeros(1, x.shape[2], 1, device=DEV), pos)
    y, _ = _rope(x, x, cos.float(), (-sin if inv else sin).float()); return y
def group(X, tau=0.7):
    X = F.normalize(X.float(), dim=-1); S_ = (X @ X.T) > tau; free = torch.ones(len(X), dtype=torch.bool, device=DEV); out = []
    while free.any():
        i = int(free.nonzero()[0]); mem = free & S_[i]; mem[i] = True; out.append(mem.nonzero().squeeze(1)); free &= ~mem
    return out
def summarise(cache, o0, loc_vis, pos_vis, h23, u_vis, cap):
    """per group: use, n, real-rep KV, GraceKV-style key + coherence, second-order m and u, value mean; per layer [4,256] each"""
    G = group(h23); G = sorted(G, key=lambda g: -float(u_vis[g].sum()))[:cap]; recs = []
    Ks = [cache.layers[li].keys[:, :, o0 + loc_vis].float() for li in FULL]; Vs = [cache.layers[li].values[:, :, o0 + loc_vis].float() for li in FULL]
    Ku = [rot(k, pos_vis, inv=True) for k in Ks]
    for g in G:
        n = len(g); gm = int(g[n // 2]); pm = pos_vis[:, :, gm:gm + 1]; rep = int(g[u_vis[g].argmax()])
        r = dict(use=float(u_vis[g].sum()), n=n, rep=[], grace=[], coh=[], m=[], u=[], v=[])
        for j in range(len(FULL)):
            ku = Ku[j][0][:, g]; mu = ku.mean(1, keepdim=True); mr = rot(mu[None], pm)[0][:, 0]
            nrm = ku.norm(dim=-1).mean(1); coh = (mu[:, 0].norm(dim=-1) / nrm).clamp(1e-3, 1.0)
            if n > 1:
                C = torch.einsum('hni,hnj->hij', ku - mu, ku - mu) / n; ev, evec = torch.linalg.eigh(C); uu = ev[:, -1:].clamp(min=0).sqrt() * evec[:, :, -1]
            else: uu = torch.zeros_like(mu[:, 0])
            ur = rot(uu[None, :, None], pm)[0][:, 0]
            r['rep'].append((Ks[j][0][:, rep].half().cpu(), Vs[j][0][:, rep].half().cpu())); r['grace'].append(mr.half().cpu()); r['coh'].append(coh.cpu())
            r['m'].append(mr.half().cpu()); r['u'].append(ur.half().cpu()); r['v'].append(Vs[j][0][:, g].mean(1).half().cpu())
        recs.append(r)
    return recs
def build(entries):   # entries: list of (per-layer K [4,256], per-layer V [4,256], replicate count)
    out = []
    for j in range(len(FULL)):
        K = torch.stack([e[0][j] for e in entries for _ in range(max(1, e[2]))], 1); V = torch.stack([e[1][j] for e in entries for _ in range(max(1, e[2]))], 1)
        out.append((K[None].to(DEV, torch.bfloat16), V[None].to(DEV, torch.bfloat16)))
    return out
for v in vids:'''
src = src.replace('\nfor v in vids:', helpers, 1)
old_ev = src[src.index("                        order = u.topk(o1 - o0).indices"):src.index("                apply_keep(cache, win, keep, P); win = keep")]
new_ev = '''                        order = u.topk(o1 - o0).indices; nt = o1 - o0; a_, b_ = S['spans'][kk]
                        top = order[:max(1, int(KEEPF * nt))]
                        toks.append([(float(u[i]), [(cache.layers[li].keys[0, :, o0 + int(i)].half().cpu(), cache.layers[li].values[0, :, o0 + int(i)].half().cpu()) for li in FULL]) for i in top])
                        ntot[0] += nt
                        mv = S['ids'][a_:b_] == VTOK; lv = mv.nonzero().squeeze(1)
                        grp += summarise(cache, o0, lv, S['pos'][:, :, a_ + lv], H23.pop(kk), u[lv], max(1, int(0.06 * nt)))
'''
src = src.replace(old_ev, new_ev)
src = src.replace("store = {f: [] for f in FRACS}; store_rand = []", "store = {}; store_rand = []; toks = []; grp = []; ntot = [0]; H23 = {}")
src = src.replace("CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)",
                  "CAP['on'] = True; CAP['H'] = {}; cache = fwd(S, a, b, cache, [k]); CAP['on'] = False; H = CAP['H']; S['VC'].pop(k, None)\n            H23[k] = H[23][S['ids'][a:b] == VTOK].clone()")
old_q = src[src.index("        cat = lambda parts:"):src.index("        fo.write(json.dumps(dict(video=v, kind='video'")]
new_q = '''        mp = maxpos(S, nC - 1); t2 = time.time(); arms = {}
        alltok = sorted([t for c in toks for t in c], key=lambda x: -x[0]); grp.sort(key=lambda r: -r['use'])
        for bf in BUDS:
            T = int(round(bf * ntot[0])); tag = f'{int(bf * 100)}%'
            arms[f'most-used tokens {tag}'] = build([([x[0] for x in t[1]], [x[1] for x in t[1]], 1) for t in alltok[:T]])
            gs = grp[:T]
            arms[f'real representative + count {tag}'] = build([([x[0] for x in g['rep']], [x[1] for x in g['rep']], g['n']) for g in gs])
            arms[f'mean key + coherence-scaled count (GraceKV-style) {tag}'] = build([(g['grace'], g['v'], int(round(g['n'] * float(g['coh'][0].mean())))) for g in gs])
            g2 = grp[:int(T / 1.5)]; ent = []
            for g in g2:
                h = max(1, int(round(g['n'] / 2)))
                ent.append(([a + b for a, b in zip(g['m'], g['u'])], g['v'], h)); ent.append(([a - b for a, b in zip(g['m'], g['u'])], g['v'], max(1, g['n'] - h)))
            arms[f'second-order representative (mean +/- spread) {tag}'] = build(ent)
        for x in byv[v]:
            if x['uid'] not in U974: continue
            r = dict(uid=x['uid'], video=v, answer=x['answer'], a=x['a'], b=x['b'], duration=x['duration'], qtype=x['qtype'], res={})
            r['res']['window only'] = ask(S, cache, None, mp, x['question'])
            for name, m in arms.items(): r['res'][name] = ask(S, cache, m, mp, x['question'])
            fo.write(json.dumps(dict(r, kind='q')) + '\\n')
        mems = None; r_n = dict(n_tokens=ntot[0], n_groups=len(grp), mean_group=float(np.mean([g['n'] for g in grp])) if grp else 0)
        fo.write(json.dumps(dict(video=v, kind='gm', **r_n)) + '\\n')
'''
src = src.replace(old_q, new_q)
src = src.replace("del cache, cA, store, store_rand, mems, S", "del cache, cA, store, store_rand, mems, S, toks, grp, arms")
doc = src[:src.index('import os')]
src = src.replace(doc, '"""Interpreter-2-b step 2: QA at equal bytes (1% / 2% of evicted-token KV bytes), 974 lvb_fact questions. Groups = greedy cosine > 0.7 of layer-23-input\nhidden states of visual tokens within each evicted chunk; groups and tokens ranked by later-use (group use = sum of members). Arms: most-used real tokens (32 KiB each);\nreal representative + count (32 KiB per group); GraceKV-style de-rotated mean key with coherence-scaled count (32 KiB); second-order representative stored as\nmean, spread u, mean value (48 KiB per group), read as two entries mean+u and mean-u each carrying half the count (cosh identity: matches the group mass to second order).\nKill (pre-registered): second-order - most-used tokens at 2% < +0.015, or second-order - GraceKV-style at 2% < +0.01."""\n')
open('lvb_gm2.py', 'w').write(src); print('ok')
