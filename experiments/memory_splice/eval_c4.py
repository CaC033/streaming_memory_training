"""Evaluate a Writer4 checkpoint: memory units + bounded raw detail store (512 / 1024 tokens; budget balanced across segments or across chunks),
other-video memory control. Asks at 120/240/480 s after evidence end."""
import os, sys, json, time, math, copy, argparse
import numpy as np, torch
ap = argparse.ArgumentParser(); ap.add_argument('--samples'); ap.add_argument('--out'); ap.add_argument('--ckpt'); ap.add_argument('--parts', default='0'); ap.add_argument('--nparts', type=int, default=5)
ap.add_argument('--dists', default='120,240,480'); ap.add_argument('--route'); ap.add_argument('--merge'); ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args(); os.makedirs(os.path.dirname(args.out), exist_ok=True)
from memc4 import *
st = torch.load(args.ckpt, map_location='cpu', weights_only=False); a = st.get('args', {})
route = args.route or a.get('route', 'cosine'); merge = args.merge or a.get('merge', 'avg')
writer = Writer4(m=a.get('m', 16), K=a.get('K', 4), route=route, merge=merge, span=a.get('span', 2)).to(DEV)
print('load', writer.load_state_dict(st['writer'], strict=False), 'route', route, 'merge', merge, flush=True); writer.eval()
W = 4096; CH = 16; DISTS = [int(x) for x in args.dists.split(',')]
PS = [int(x) for x in args.parts.replace(':', ',').split(',')]; ALL = json.load(open(args.samples)); samples = [x for i, x in enumerate(ALL) if i % args.nparts in PS]
if args.limit: samples = samples[:args.limit]
done = set(json.loads(l)['qid'] for l in open(args.out)) if os.path.exists(args.out) else set(); fo = open(args.out, 'a'); prev_items = None
for s in samples:
    if s['qid'] in done: continue
    t0 = time.time(); S = build_gpu(build_cpu(s)); nC = len(S['spans']); q = s['question']; seed_of(s['qid'])
    asks = {}
    for d in DISTS:
        k = max(S['ev_chunks'][-1], math.ceil((S['ev'][1] + d) / CH) - 1)
        if k < nC: asks.setdefault(k, []).append(d)
    rec = dict(qid=s['qid'], type=s['type'], answer=s['answer'], ev_chunks=S['ev_chunks'], res={})
    stores = {f'{md}{c}': RawStore(c, md) for md in ('seg', 'chunk') for c in (512, 1024)}
    def on_ask(k, cache, cA, bank, mem, stores):
        mp = maxpos(S, k)
        def L(m_, base=cache):
            c1 = copy.deepcopy(base); set_mem(c1, m_); return answer(S, c1, mp, q)[0].log_softmax(0).cpu().numpy().round(4).tolist()
        pm = kv_with_pos(writer, prev_items, [it['pos'] for it in bank['items']]) if prev_items else None
        for d in asks[k]:
            r = rec['res'].setdefault(str(d), {})
            r['full KV'] = L(None, cA); r['window only'] = L(None)
            for c in (512, 1024):
                r[f'raw {c}, balanced by chunk'] = L(stores[f'chunk{c}'].kv()); r[f'raw {c}, balanced by segment'] = L(stores[f'seg{c}'].kv())
                r[f'memory + raw {c}, balanced by segment'] = L(catkv([mem, stores[f'seg{c}'].kv()]))
                r[f'memory + raw {c}, balanced by chunk'] = L(catkv([mem, stores[f'chunk{c}'].kv()]))
            r['memory'] = L(mem)
            EVC = all_ev_chunks(s)
            for c in (512, 1024):
                rw = stores[f'chunk{c}'].kv_without(EVC); r[f'raw {c} without evidence details'] = L(rw)
                r[f'memory + raw {c} without evidence details'] = L(catkv([mem, rw]))
            if pm is not None: r['other video memory + raw 512 without evidence details'] = L(catkv([pm, stores['chunk512'].kv_without(EVC)]))
            if pm is not None: r['other video memory + raw 512, balanced by segment'] = L(catkv([pm, stores['seg512'].kv()]))
            r['n'] = dict(memory=0 if mem is None else int(mem[0][0].shape[2]), items=len(bank['items']), counts=[it['count'] for it in bank['items']],
                          raw512=0 if stores['seg512'].K is None else int(stores['seg512'].K[0].shape[2]), ev_raw512=stores['chunk512'].n_from(all_ev_chunks(s)), ev_last=S['ev_chunks'], ev_all=all_ev_chunks(s))
    with torch.no_grad():
        cache, cA, bank, mem = stream4(S, writer, W, stores, asks=asks, on_ask=on_ask, full=True)
    prev_items = [dict(tok=it['tok'].detach(), pos=it['pos']) for it in bank['items']]
    rec['sec'] = round(time.time() - t0, 1); fo.write(json.dumps(rec) + '\n'); fo.flush(); print(s['qid'], rec['sec'], flush=True)
    del cache, cA, S, stores; torch.cuda.empty_cache()
print('ALL_DONE', flush=True)
