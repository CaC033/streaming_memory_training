"""Fixed total budget: K general units x m tokens + raw details (per-chunk equal quota, later-use), vs raw details only at the same total.
Also logs how well each unit reproduces the details of the chunk written into it (relative attention-output error, own-token probes)."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples', default='data/interrupt_test.json'); ap.add_argument('--out'); ap.add_argument('--ckpt')
ap.add_argument('--route', default='time'); ap.add_argument('--caps', default='512,576'); ap.add_argument('--main_cap', type=int, default=512)
ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=5); ap.add_argument('--dists', default='120,240,480'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
from memc4 import _att
st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
writer = Writer4(m=a.get('m', 16), K=a.get('K', 4), route=args.route, merge='exact', span=a.get('span', 2)).to(DEV)
print('load', writer.load_state_dict(st['writer'], strict=False), 'm', writer.m, 'route', args.route, flush=True); writer.eval()
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]; CAPS = [int(x) for x in args.caps.split(',')]
PS = [int(x) for x in args.parts.split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a'); prev_items = None
def attn_out(q, K, V):
    rep = q.shape[1] // K.shape[1]; K = K.repeat_interleave(rep, 1).float(); V = V.repeat_interleave(rep, 1).float()
    return torch.softmax(q.float() @ K.transpose(-1, -2) / math.sqrt(q.shape[-1]), -1) @ V
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid']); P = S['P']; EVC = all_ev_chunks(s)
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], res={}); err = {}
    stores = {cp: RawStore(cp, 'chunk') for cp in CAPS}
    with torch.no_grad():
        c0 = fwd(S, 0, P, None); cache = copy.deepcopy(c0); cA = copy.deepcopy(c0); bank = dict(items=[]); win = []; Hs = {}; mem = None; use = {}
        for k in range(nC):
            a_, b_ = S['spans'][k]; cA = fwd(S, a_, b_, cA, [k])
            n = set_mem(cache, detach_mem(mem)); CAP['on'] = True; CAP['H'] = {}
            cache = fwd(S, a_, b_, cache, [k]); CAP['on'] = False; strip_mem(cache, n); H = CAP['H']; Hs[k] = H
            win.append((k, b_ - a_)); off = P; pos_in = {}
            for kk, nn_ in win: pos_in[kk] = (off, off + nn_); off += nn_
            for kk in pos_in:
                if kk == k: continue
                o0, o1 = pos_in[kk]; tot = 0
                for li in FULL: tot = tot + _att(queries(H, li, S['pos'][:, :, a_:b_], n=128), cache.layers[li].keys)[:, :, o0:o1].sum((0, 1))
                use[kk] = use.get(kk, 0) + tot
            keep = keep_recent(win, W)
            if len(keep) < len(win):
                gone = [kk for kk, _ in win if kk not in {x for x, _ in keep}]; pend = []
                for kk in gone:
                    o0, o1 = pos_in[kk]; u = use.pop(kk, torch.zeros(o1 - o0, device=DEV)); tp = u.topk(max(1, round(0.10 * (o1 - o0)))); idx = tp.indices + o0
                    pend.append((kk, [cache.layers[li].keys[:, :, idx].clone() for li in FULL], [cache.layers[li].values[:, :, idx].clone() for li in FULL], tp.values, S['pos'][:, :, S['spans'][kk][0]:S['spans'][kk][1]]))
                apply_keep(cache, win, keep, P); win = keep
                for kk, Kr, Vr, sv, spans in pend:
                    Hk = Hs.pop(kk); uid = writer.write(bank, Hk, maxpos(S, kk), k); bank.pop('relabel', None)
                    it = [i for i in bank['items'] if i['uid'] == uid][0]; U = writer.kv(dict(items=[it])); e = 0.0
                    for i, li in enumerate(FULL):
                        pq = queries(Hk, li, spans, n=32); o_r = attn_out(pq, Kr[i], Vr[i]); o_u = attn_out(pq, U[i][0], U[i][1])
                        e += float((((o_u - o_r) ** 2).sum(-1) / ((o_r ** 2).sum(-1) + 1e-6)).mean())
                    err[kk] = e / len(FULL)
                    for cp, stt in stores.items(): stt.add(Kr, Vr, sv, kk, kk)
                mem = writer.kv(bank)
            for d in asks.get(k, []):
                mp = maxpos(S, k)
                def L(m_, base=cache):
                    c1 = copy.deepcopy(base); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
                r = rec['res'].setdefault(str(d), {}); r['full KV'] = L(None, cA); r['window only'] = L(None); r['memory'] = L(mem)
                for cp, stt in stores.items():
                    r[f'raw {cp}'] = L(stt.kv()); r[f'memory + raw {cp}'] = L(catkv([mem, stt.kv()]))
                    rw = stt.kv_without(EVC); r[f'raw {cp} without evidence details'] = L(rw); r[f'memory + raw {cp} without evidence details'] = L(catkv([mem, rw]))
                if prev_items: r[f'other video memory + raw {args.main_cap} without evidence details'] = L(catkv([kv_with_pos(writer, prev_items, [it['pos'] for it in bank['items']]), stores[args.main_cap].kv_without(EVC)]))
                r['n'] = dict(memory_tokens=0 if mem is None else int(mem[0][0].shape[2]), unit_error_mean=float(np.mean(list(err.values()))) if err else None,
                              unit_error_evidence=float(np.mean([err[c_] for c_ in EVC if c_ in err])) if any(c_ in err for c_ in EVC) else None)
    prev_items = [dict(tok=it['tok'].detach(), pos=it['pos']) for it in bank['items']]
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, cA, S, stores; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
